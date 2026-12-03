"""Behavioral checks for the two-factor QD ablation, using adversarial metrics."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from coopbench.ablation import (
    AblationQDController, AblationQDDatabase, SuccessOnlyContextBuilder, configure, selection_key,
)
from coopbench.configuration import OBJECTIVES
from coopbench.optimization import configure as original_configure
from coopbench.spec import DESCRIPTORS
from skydiscover.config import Config
from skydiscover.context_builder.default.builder import DefaultContextBuilder
from skydiscover.search.base_database import Program

VARIANTS = ('qd_success_only', 'qd_no_pilot', 'qd_success_only_no_pilot')


def raw_config(method, task='aggregation', pilot=None):
    if pilot is None:
        pilot = 0 if 'no_pilot' in method else 30
    return configure(method, 'qwen', 42, Path('/tmp/qd_ablation_unit'), 'test-source',
                     task=task, total=100, pilot=pilot)


def make_db(method):
    raw = raw_config(method)
    return AblationQDDatabase('adaptive_hqd', Config.from_dict(deepcopy(raw)).search.database), raw


def program(name, success=8, dense=.5, timestamp=1., xy=(.1, .1)):
    m = dict(validity=1, success_count=success, success_rate=success / 8,
             raw_success_rate=1., combined_score=dense * 1e12,
             worst_quality=dense, mean_quality=dense, collision_rate=1 - dense,
             worst_quality_bin=int(dense * 100), mean_quality_bin=int(dense * 100),
             safety_bin=int(dense * 100),
             **{name: .1 for name in DESCRIPTORS},
             **{name + '_std': .01 for name in DESCRIPTORS})
    m.update(dispersion=xy[0], motion_alignment=xy[1])
    return Program(id=name, solution=f'# {name}\n', metrics=m, timestamp=timestamp,
                   iteration_found=int(timestamp))


class AblationTests(TestCase):
    def test_factor_matrix_and_fixed_budget(self):
        for method in ('qd_full', *VARIANTS):
            with self.subTest(method=method):
                raw = raw_config(method)
                db = raw['search']['database']
                self.assertEqual(raw['max_iterations'], 100)
                self.assertEqual(raw['max_parallel_iterations'], 1)
                self.assertEqual(raw['coopbench']['pilot'], 0 if 'no_pilot' in method else 30)
                self.assertEqual(raw['coopbench']['train_seeds'], list(range(1000, 1008)))
                self.assertEqual(raw['coopbench']['settings']['horizon'], 300)
                self.assertEqual(db['num_islands'], 3)
                self.assertEqual(db['population_size'], 40)
                self.assertEqual(db['behavior_descriptor_bins'], 3)
                self.assertEqual(db['quality_objectives'], ['success_count'] if 'success_only' in method
                                 else OBJECTIVES + ['mean_quality', 'worst_quality'])
                # Pilot's descriptor-selection criterion is a separate, preserved factor.
                self.assertEqual(db['adaptive_descriptor_quality_metrics'], OBJECTIVES)

    def test_full_preserves_original_effective_search(self):
        raw = raw_config('qd_full')
        old = original_configure('adaptive_hqd', 'qwen', 42, Path('/tmp/qd_ablation_unit'),
                                 'test-source', task='aggregation', total=100, pilot=30)
        # The historical Qwen batch's native_qwen_job.py adds this transport seed.
        old['llm']['extra_body']['seed'] = 42
        for field in ('evaluator', 'max_iterations', 'max_parallel_iterations', 'language',
                      'diff_based_generation', 'checkpoint_interval', 'prompt', 'llm'):
            self.assertEqual(raw[field], old[field], field)
        for key, value in old['search']['database'].items():
            self.assertEqual(raw['search']['database'][key], value, key)
        for field in ('settings', 'train_seeds', 'total', 'pilot'):
            self.assertEqual(raw['coopbench'][field], old['coopbench'][field])

    def test_dense_metrics_cannot_break_success_only_ties(self):
        for method in ('qd_success_only', 'qd_success_only_no_pilot'):
            db, _ = make_db(method)
            early = program('early', dense=.01, timestamp=1)
            late = program('late', dense=.99, timestamp=2)
            before = db._is_better(late, early)
            early.metrics.update(worst_quality=1., mean_quality=1., collision_rate=0.,
                                 worst_quality_bin=100, mean_quality_bin=100, safety_bin=100,
                                 combined_score=1e20)
            late.metrics.update(worst_quality=0., mean_quality=0., collision_rate=1.,
                                worst_quality_bin=0, mean_quality_bin=0, safety_bin=0,
                                combined_score=-1e20)
            self.assertEqual(before, db._is_better(late, early))
            late.metrics.update(success_count=7, success_rate=7 / 8, combined_score=1e30)
            self.assertTrue(db._is_better(early, late))

    def test_full_quality_still_breaks_success_ties(self):
        db, _ = make_db('qd_full')
        low, high = program('low', dense=.1, timestamp=1), program('high', dense=.9, timestamp=2)
        self.assertTrue(db._is_better(high, low))

    def test_success_only_gate_ignores_dense_regressions(self):
        for method in ('qd_success_only', 'qd_success_only_no_pilot'):
            db, raw = make_db(method)
            controller = AblationQDController.__new__(AblationQDController)
            controller.database = db
            controller.config = Config.from_dict(deepcopy(raw))
            parent = program('parent', success=7, dense=.9)
            child = dict(parent.metrics, worst_quality=0., mean_quality=0., collision_rate=1.,
                         raw_success_rate=0., worst_quality_bin=0, mean_quality_bin=0,
                         safety_bin=0, combined_score=-1.)
            for operator in ('refine', 'recombine', 'feasibility'):
                db.coop_sample = dict(operator=operator, geometry_solved=True, beam='leader')
                self.assertIsNone(controller._candidate_rejection(parent, child), (method, operator))
                worse = dict(child, success_count=6, success_rate=6 / 8)
                self.assertIsNotNone(controller._candidate_rejection(parent, worse), (method, operator))

    def test_validation_uses_only_success_for_ablated_quality(self):
        first = {'metrics': program('a', success=7, dense=.99).metrics}
        second = {'metrics': program('b', success=7, dense=.01).metrics}
        for method in ('qd_success_only', 'qd_success_only_no_pilot'):
            self.assertEqual(selection_key(first, method), selection_key(second, method))
            second['metrics'].update(success_count=8, success_rate=1.)
            self.assertGreater(selection_key(second, method), selection_key(first, method))
            second['metrics'].update(success_count=7, success_rate=7 / 8)
        self.assertGreater(selection_key(first, 'qd_full'), selection_key(second, 'qd_full'))

    def test_no_pilot_has_fixed_descriptors_before_first_candidate(self):
        for method in ('qd_no_pilot', 'qd_success_only_no_pilot'):
            db, _ = make_db(method)
            self.assertTrue(db.behavior_descriptor_partition_frozen)
            self.assertEqual(db.behavior_descriptor_names, ['dispersion', 'motion_alignment'])
            for name in db.behavior_descriptor_names:
                self.assertEqual(len(db.behavior_descriptor_bin_edges[name]), 2)
                for got, expected in zip(db.behavior_descriptor_bin_edges[name], (1 / 3, 2 / 3)):
                    self.assertAlmostEqual(got, expected)
            with patch.object(db, '_freeze_pilot_partition', side_effect=AssertionError('Pilot called')):
                for i in range(5):
                    db.add(program(f'fixed{i}', success=i, xy=(i * .2, 1 - i * .2), timestamp=i),
                           iteration=i, target_island=i % 3)
                db.set_search_iteration(1)
                db.sample(2)
            self.assertEqual(len(db.adaptive_pilot_records), 0)
            self.assertNotEqual(db.coop_sample['operator'], 'structural_pilot')
            self.assertEqual(db._calculate_feature_coords(program('probe', xy=(.2, .8))), [0, 2])

    def test_success_only_preserves_actual_pilot(self):
        db, _ = make_db('qd_success_only')
        self.assertFalse(db.behavior_descriptor_partition_frozen)
        for i in range(3):
            db.add(program(f'pilot{i}', success=i, timestamp=i), iteration=i)
        self.assertFalse(db.behavior_descriptor_partition_frozen)
        self.assertEqual(len(db.adaptive_pilot_records), 3)
        db.sample(2)
        self.assertEqual(db.coop_sample['operator'], 'structural_pilot')

    def test_migration_cannot_prefer_packed_dense_score(self):
        db, _ = make_db('qd_success_only_no_pilot')
        good = program('successful', success=8, dense=.01, xy=(.1, .1))
        bad = program('dense_only', success=7, dense=.99, xy=(.9, .9))
        db.programs = {p.id: p for p in (good, bad)}
        db.islands = [{good.id, bad.id}, set(), set()]
        db.migration_rate = .1
        migrated = []
        with patch.object(db, 'add', side_effect=lambda p, **kw: migrated.append((p, kw))):
            db._migrate_programs()
        self.assertEqual(len(migrated), 2)
        self.assertEqual({p.parent_id for p, _ in migrated}, {good.id})

    def test_cell_elite_does_not_exchange_success_for_dense_quality(self):
        db, _ = make_db('qd_success_only_no_pilot')
        good = program('good', success=8, dense=.01, timestamp=1)
        bad = program('bad', success=7, dense=.99, timestamp=2)
        db.add(good, iteration=1, target_island=0)
        db.add(bad, iteration=2, target_island=0)
        self.assertEqual(db.get_best_program().id, good.id)
        self.assertEqual(next(iter(db.island_feature_maps[0].values())), good.id)

    def test_prompt_history_ranking_and_trends_use_success(self):
        builder = SuccessOnlyContextBuilder(Config.from_dict(deepcopy(raw_config('qd_success_only'))))
        good = program('successful', success=8, dense=.01)
        bad = program('dense_only', success=7, dense=.99)
        good.metadata['changes'] = 'SUCCESSFUL_MECHANISM'
        bad.metadata['changes'] = 'DENSE_ONLY_MECHANISM'
        rendered = builder._format_previous_attempts([bad, good], num_previous_attempts=1)
        self.assertIn('SUCCESSFUL_MECHANISM', rendered)
        self.assertNotIn('DENSE_ONLY_MECHANISM', rendered)
        equal = dict(good.metrics, mean_quality=1., combined_score=1e30)
        outcome = builder._determine_outcome(equal, good.metrics).lower()
        self.assertNotIn('improvement', outcome)
        self.assertNotIn('regression', outcome)
        advice = builder._identify_improvement_areas('pass', equal, [good]).lower()
        self.assertNotIn('combined_score', advice)
        self.assertNotIn('combined score improved', advice)

    def test_actual_controller_prompts_never_optimize_combined_score(self):
        for method in ('qd_success_only', 'qd_success_only_no_pilot'):
            db, raw = make_db(method)
            parent = program('parent', success=7, dense=.9)
            db.add(parent, iteration=1)
            controller = AblationQDController.__new__(AblationQDController)
            controller.database = db
            controller.config = Config.from_dict(deepcopy(raw))
            controller._prompt_context = {}
            controller._init_context_builder()
            cases = [('feasibility', False, 'leader'), ('feasibility', True, 'leader'),
                     ('feasibility', False, 'restart'), ('refine', True, 'leader'),
                     ('recombine', True, 'leader'), ('diverse', True, 'leader')]
            if 'no_pilot' not in method:
                cases.append(('structural_pilot', False, 'leader'))
            for operator, geometry_solved, beam in cases:
                with self.subTest(method=method, operator=operator, geometry=geometry_solved, beam=beam):
                    db.coop_sample = dict(operator=operator, geometry_solved=geometry_solved, beam=beam)
                    prompt = controller._build_prompt({'Parent': parent}, {}, [])
                    text = (prompt['system'] + '\n' + prompt['user']).lower()
                    self.assertNotRegex(text, r'(?:improve|maximize|high|improving)[^\n]{0,50}combined[ _]score')
                    self.assertNotIn('similar combined_score', text)
                    self.assertIn('only performance objective', text)

    def test_success_prompt_changes_are_isolated_from_full_control(self):
        SuccessOnlyContextBuilder(Config.from_dict(deepcopy(raw_config('qd_success_only'))))
        full = DefaultContextBuilder(Config.from_dict(deepcopy(raw_config('qd_full'))))
        self.assertIn('improve its COMBINED_SCORE',
                      full.template_manager.get_template('full_rewrite_user_message'))
