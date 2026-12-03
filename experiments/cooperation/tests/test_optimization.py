import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from coopbench import ROOT
from coopbench.configuration import OBJECTIVES, configuration
from coopbench.feedback import diagnostics
from coopbench.optimization import CooperativeQDDatabase, CooperativeQDController, configure
from coopbench.run import evaluate_once, run
from coopbench.spec import DESCRIPTORS, Settings, SPLITS
from coopbench.storage import digest
from skydiscover.config import Config
from skydiscover.search.base_database import Program


def make_db(task="aggregation"):
    raw = configure("adaptive_hqd", "oss", 42, Path("/tmp/qd_test"), "source", task=task, total=30, pilot=9)
    db = CooperativeQDDatabase("adaptive_hqd", Config.from_dict(deepcopy(raw)).search.database)
    return db, raw


def program(index, success=8, quality=.651, **kwargs):
    metrics = dict(success_count=success, combined_score=success * 101**3 + 60 * 101**2 + 65 * 101 + 100,
                   validity=1, success_rate=success / 8, worst_quality=.603,
                   mean_quality=quality, collision_rate=0, worst_quality_bin=60, mean_quality_bin=65, safety_bin=100,
                   **{name: .1 + .05 * index for name in DESCRIPTORS})
    return Program(id=str(index), solution=f"# program {index}\n", metrics=metrics,
                   iteration_found=index, timestamp=index, **kwargs)


class OptimizationTests(unittest.TestCase):
    def test_protocol_and_only_exact_score_ties_refined(self):
        db, raw = make_db()
        base = configuration("adaptive_hqd", "oss", 42, Path("/tmp/qd_test"), "source", task="aggregation", total=30, pilot=9)
        for field in ("llm", "evaluator", "max_iterations", "max_parallel_iterations"):
            self.assertEqual(raw[field], base[field])
        for field in ("settings", "train_seeds", "total", "pilot"):
            self.assertEqual(raw["coopbench"][field], base["coopbench"][field])
        self.assertFalse(raw["diff_based_generation"])
        self.assertEqual(raw["search"]["database"]["quality_objectives"][:4], OBJECTIVES)
        a, b = program(1), program(2, quality=.659)
        self.assertTrue(db._is_better(b, a))
        b.metrics["safety_bin"] = 99
        self.assertFalse(db._is_better(b, a))
        b.metrics["success_count"] = 7
        b.metrics["mean_quality"] = 1
        self.assertFalse(db._is_better(b, a))

    def test_pilot_restarts_from_initial_policy(self):
        db, _ = make_db()
        initial, best = program(0, success=0), program(1)
        db.programs = {p.id: p for p in (initial, best)}
        db.initial_program_id = initial.id
        db.best_program_id = best.id
        self.assertEqual(db._adaptive_pilot_parent().id, initial.id)
        db.adaptive_pilot_style_attempts["0"] = 1
        self.assertEqual(db._adaptive_pilot_parent().id, initial.id)
        db.adaptive_pilot_style_attempts["0"] = 3
        self.assertEqual(db._adaptive_pilot_parent().id, initial.id)

    def test_quality_gate_uses_retries_without_filtering_pilot_diversity(self):
        db, raw = make_db()
        parent = program(1, success=0, quality=.50)
        controller = CooperativeQDController.__new__(CooperativeQDController)
        controller.database = db
        controller.config = Config.from_dict(deepcopy(raw))

        db.coop_sample = {"operator": "structural_pilot"}
        self.assertIsNone(controller._candidate_rejection(parent, dict(parent.metrics, mean_quality=.10)))

        db.coop_sample = {"operator": "feasibility"}
        self.assertIsNone(controller._candidate_rejection(
            parent, dict(parent.metrics, mean_quality=.10)))
        self.assertIsNone(controller._candidate_rejection(
            parent, dict(parent.metrics, success_count=1, combined_score=101**3)))

        geometry = program(3, success=0, quality=.98)
        geometry.metrics.update(raw_success_rate=1., collision_rate=.06)
        db.coop_sample = {"operator": "feasibility", "geometry_solved": True}
        self.assertIn("FEASIBILITY_GATE", controller._candidate_rejection(
            geometry, dict(geometry.metrics, raw_success_rate=0., collision_rate=.01)))
        self.assertIn("FEASIBILITY_GATE", controller._candidate_rejection(
            geometry, dict(geometry.metrics, raw_success_rate=1., collision_rate=.06)))
        self.assertIsNone(controller._candidate_rejection(
            geometry, dict(geometry.metrics, raw_success_rate=1., collision_rate=.04)))

        db.coop_sample = {"operator": "feasibility", "geometry_solved": True,
                          "beam": "restart"}
        self.assertIsNone(controller._candidate_rejection(
            geometry, dict(geometry.metrics, raw_success_rate=0., collision_rate=1.)))

        feasible = program(2, success=8, quality=.65)
        db.coop_sample = {"operator": "refine"}
        self.assertIn("QUALITY_GATE", controller._candidate_rejection(
            feasible, dict(feasible.metrics, mean_quality=.64)))
        self.assertIsNone(controller._candidate_rejection(
            feasible, dict(feasible.metrics, mean_quality=.66)))

    def test_local_diff_mode_only_after_geometry_is_solved(self):
        db, raw = make_db()
        controller = CooperativeQDController.__new__(CooperativeQDController)
        controller.database = db
        controller.config = Config.from_dict(deepcopy(raw))
        parent = "x = 1\n"

        db.coop_sample = {"operator": "feasibility", "geometry_solved": False}
        self.assertFalse(controller._local_edit_mode())
        child, _, error = controller._parse_llm_response(
            "```python\nx = 2\n```", parent, 1, 1, 3)
        self.assertEqual(child, "x = 2")
        self.assertIsNone(error)

        db.coop_sample = {"operator": "feasibility", "geometry_solved": True}
        self.assertTrue(controller._local_edit_mode())
        child, _, error = controller._parse_llm_response(
            "<<<<<<< SEARCH\nx = 1\n=======\nx = 3\n>>>>>>> REPLACE", parent, 2, 1, 3)
        self.assertEqual(child, "x = 3\n")
        self.assertIsNone(error)

        db.coop_sample = {"operator": "diverse"}
        self.assertFalse(controller._local_edit_mode())

        db.coop_sample = {"operator": "feasibility", "geometry_solved": True,
                          "beam": "restart"}
        self.assertFalse(controller._local_edit_mode())

    def test_crossing_restart_requires_complete_public_schedule(self):
        db, raw = make_db("crossing")
        controller = CooperativeQDController.__new__(CooperativeQDController)
        controller.database = db
        controller.config = Config.from_dict(deepcopy(raw))
        db.coop_sample = {"operator": "feasibility", "geometry_solved": False,
                          "beam": "restart"}

        child, _, error = controller._parse_llm_response(
            "```python\ndef compute_velocities(*args):\n    return 0\n```", "x = 1\n", 13, 1, 3)
        self.assertIsNotNone(child)
        self.assertIn("STRUCTURE_GATE", error)

        comments_only = """# argsort(kind='stable') and rank[start + order] = arange(5)
# stages 45 90 165 220, geometry .23 .28 .29 .18 .78 .65 1.77
# crossing_targets .32, target position velocity 2.4 3.0
def compute_velocities(*args):
    return 0
"""
        _child, _, error = controller._parse_llm_response(
            f"```python\n{comments_only}\n```", "x = 1\n", 13, 2, 3)
        self.assertIn("STRUCTURE_GATE", error)

        source = """import numpy as np
_queue_rank = None
def compute_velocities(observation, step_idx, config):
    global _queue_rank
    position, velocity = observation[:, :2], observation[:, 2:4]
    crossing_targets = config["crossing_targets"]
    if _queue_rank is None:
        _queue_rank = np.empty(10, dtype=int)
        for start in (0, 5):
            order = np.argsort(position[start:start + 5, 1], kind="stable")
            _queue_rank[start + order] = np.arange(5)
    rank = _queue_rank
    side = np.where(np.arange(10) < 5, -1.0, 1.0)
    lane = np.where(np.arange(10) < 5, -0.23, 0.23)
    if step_idx<45:
        x, y = side*(0.78+0.29*rank), lane+(rank-2)*0.18
    elif step_idx<90:
        x, y = side*(0.65+0.28*rank), lane
    elif step_idx<165:
        x, y = -side*(1.77-0.28*rank), lane
    elif step_idx<220:
        x, y = -side*(1.77-0.28*rank), crossing_targets[:, 1]
    else:
        x, y = crossing_targets[:, 0], crossing_targets[:, 1]
    target = np.column_stack((x, y))
    distance = np.linalg.norm(position[:, None] - position[None, :], axis=-1)
    separation = np.where(distance[..., None] < 0.32, 0.0, 0.0).sum(axis=1)
    return 2.4*(target-position)-3.0*velocity+separation
"""
        child, _, error = controller._parse_llm_response(
            f"```python\n{source}\n```", "x = 1\n", 13, 3, 3)
        self.assertIsNone(error)

    def test_crossing_restart_rejects_order_as_rank(self):
        from coopbench.optimization import crossing_structure_missing
        wrong = """import numpy as np
def compute_velocities(observation, step_idx, config):
    position, velocity = observation[:, :2], observation[:, 2:4]
    crossing_targets = config["crossing_targets"]
    rank = np.argsort(position[:, 1], kind="stable")
    lane = np.where(np.arange(10) < 5, -0.23, 0.23)
    if step_idx < 45: target = position * 0 + 0.78 + 0.29 + 0.18
    elif step_idx < 90: target = position * 0 + 0.65 + 0.28
    elif step_idx < 165: target = position * 0 + 1.77
    elif step_idx < 220: target = crossing_targets
    else: target = crossing_targets
    return 2.4 * (target - position) - 3.0 * velocity + 0.32 * lane[:, None]
"""
        self.assertIn("inverse rank assignment", " ".join(crossing_structure_missing(wrong)))

    def test_new_cells_participate_and_islands_rotate(self):
        db, _ = make_db()
        ps = [program(i + 1, quality=.655 + .001 * i) for i in range(4)]
        db.programs = {p.id:p for p in ps}
        db.best_program_id = ps[-1].id
        db.behavior_descriptor_partition_frozen = True
        db.behavior_descriptor_bin_edges = {name:[.33,.66] for name in db.behavior_descriptor_names}
        db.hqd_refinement_started = True
        db.hqd_refinement_niches = ["0-0"]
        cells = dict(zip(["0-0", "0-1", "1-0", "2-2"], ps))
        db.island_feature_maps = [{n:p.id for n,p in cells.items()}, {}, {}]
        operators, islands, selected = [], [], []
        for it in range(10, 20):
            db.set_search_iteration(it)
            parent, _ = db.sample(2)
            operators.append(db.coop_sample["operator"])
            islands.append(db.coop_sample["target_island"])
            selected.append(db.coop_sample["target_niche"])
        self.assertEqual(operators[:5], ["refine", "refine", "recombine", "refine", "diverse"])
        self.assertEqual(islands[:6], [0,1,2,0,1,2])
        self.assertIn("2-2", selected)
        self.assertGreater(len(set(selected)), 1)
        self.assertEqual(db.island_feature_maps[0], {n:p.id for n,p in cells.items()})

    def test_feasibility_beam_periodically_restarts_from_initial(self):
        db, _ = make_db()
        initial = program(0, success=0, quality=.10)
        leader = program(1, success=0, quality=.70)
        db.programs = {p.id: p for p in (initial, leader)}
        db.initial_program_id = initial.id
        db.best_program_id = leader.id
        db.behavior_descriptor_partition_frozen = True
        db.behavior_descriptor_bin_edges = {name: [.33, .66]
                                            for name in db.behavior_descriptor_names}
        db.island_feature_maps = [{"0-0": initial.id, "1-1": leader.id}, {}, {}]

        db.set_search_iteration(10)
        parent, context = db.sample(5)
        self.assertEqual(next(iter(parent.values())).id, leader.id)
        self.assertEqual(db.coop_sample["beam"], "leader")

        db.set_search_iteration(13)
        parent, context = db.sample(5)
        self.assertEqual(next(iter(parent.values())).id, initial.id)
        self.assertEqual(db.coop_sample["beam"], "restart")
        self.assertEqual(context["Complementary pilot elites"], [])

    def test_crossing_restarts_even_after_reachability_is_solved(self):
        db, _ = make_db("crossing")
        initial = program(0, success=0, quality=.10)
        leader = program(1, success=0, quality=.98)
        leader.metrics.update(raw_success_rate=1., collision_rate=.05)
        db.programs = {p.id: p for p in (initial, leader)}
        db.initial_program_id = initial.id
        db.best_program_id = leader.id
        db.behavior_descriptor_partition_frozen = True
        db.behavior_descriptor_bin_edges = {name: [.33, .66]
                                            for name in db.behavior_descriptor_names}
        db.island_feature_maps = [{"0-0": initial.id, "1-1": leader.id}, {}, {}]

        db.set_search_iteration(13)
        parent, context = db.sample(5)
        self.assertEqual(next(iter(parent.values())).id, initial.id)
        self.assertEqual(db.coop_sample["beam"], "restart")
        self.assertTrue(db.coop_sample["geometry_solved"])
        self.assertEqual(context["Complementary pilot elites"], [])

    def test_feedback_drops_private_seed_and_orders_failures(self):
        rows = [dict(seed=2001, success=True, raw_success=True, mean_quality=.9, collision_rate=0,
                     keyframes=[], quality=.9),
                dict(seed=2002, success=False, raw_success=True, mean_quality=.8, collision_rate=.2,
                     keyframes=[dict(step=1,metrics=dict(quality=.3,collision_pairs=2))], quality=.8)]
        evidence = diagnostics(dict(episodes=rows))
        self.assertEqual(evidence[0]["scene"], 1)
        self.assertNotIn('seed', json.dumps(evidence))
        self.assertEqual(evidence[0]["temporal_samples"][0]["metrics"]["collision_pairs"], 2)

    def test_prompt_contains_parent_deltas_and_full_error(self):
        db, raw = make_db()
        p = program(1, metadata={"parent_metrics": dict(mean_quality=.5)}, artifacts={"task_feedback":"measured"})
        db.programs[p.id] = p
        controller = CooperativeQDController.__new__(CooperativeQDController)
        controller.database = db
        controller.config = Config.from_dict(deepcopy(raw))
        prompt = controller._build_prompt({"header":p}, {}, [{"metadata":{"error":"empty array"}, "solution":"broken()"}])
        self.assertIn('"mean_quality": 0.151', prompt['user'])
        self.assertIn('broken()', prompt['user'])
        self.assertIn('QUALITY-PRESERVING QD REFINEMENT', prompt['system'])

    def test_validation_disqualifies_candidate_but_not_infrastructure(self):
        error = dict(metrics=dict(validity=0,error="ValueError: empty sequence",combined_score=-1),
                     failure=dict(traceback='File "<candidate>", line 9'))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'validation/x.json'
            with patch('coopbench.run.isolated_evaluate',return_value=error) as call:
                self.assertEqual(evaluate_once('bad',Settings('coverage'),[2000],path,True)['metrics']['validity'],0)
                evaluate_once('bad',Settings('coverage'),[2000],path,True)
                self.assertEqual(call.call_count,1)
            with patch('coopbench.run.isolated_evaluate',return_value=dict(metrics=dict(error='Policy worker exited without result'))):
                with self.assertRaises(RuntimeError):
                    evaluate_once('bad',Settings('coverage'),[2000],Path(tmp)/'fatal.json',True)


if __name__ == '__main__':
    unittest.main()
