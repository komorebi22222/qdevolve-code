import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch

from coopbench.configuration import METHODS, OBJECTIVES, configuration
from coopbench.environment import CoopEnv
from coopbench.evaluator import aggregate, isolated_evaluate
from coopbench.metrics import Tracker, dtw_distance, instantaneous, rigid_error
from coopbench.policy import load_policy
from coopbench.spec import SPLITS, TASKS, Settings, bridge_targets, crossing_targets, public_config, shape_targets

torch.set_num_threads(1)


def ring(radius=.3, center=(0, 0)):
    angles = np.arange(10) * 2 * np.pi / 10
    return radius * np.column_stack((np.cos(angles), np.sin(angles))) + center


class BenchmarkTests(unittest.TestCase):
    def test_all_observations_and_step(self):
        for task in TASKS:
            with self.subTest(task=task):
                env = CoopEnv(Settings(task, horizon=20), 123)
                try:
                    obs = env.observation.copy()
                    self.assertEqual(obs.shape, (10, 61))
                    neighbors = obs[:, 4:49].reshape(10, 9, 5)
                    invalid = neighbors[:, :, 4] == 0
                    self.assertTrue((neighbors[invalid] == 0).all())
                    distance = np.linalg.norm(neighbors[:, :, :2], axis=-1)
                    self.assertTrue((distance <= env.settings.visibility + 1e-5).all())
                    self.assertTrue((obs[:, 49:] >= 0).all())
                    self.assertTrue((obs[:, 49:] <= env.settings.visibility).all())
                    p, v, reference, reference_v = env.state()
                    np.testing.assert_allclose(obs[:, :2], p - reference, atol=1e-6)
                    np.testing.assert_allclose(obs[:, 2:4], v - reference_v, atol=1e-6)
                    cfg = public_config(env.settings)
                    self.assertNotIn("seed", cfg)
                    self.assertNotIn("reference_phase", cfg)
                    _, reward, done, metrics = env.step(np.ones((10, 2)))
                    self.assertTrue(np.isfinite(reward))
                    self.assertFalse(done)
                    self.assertEqual(env.env.scenario.audit_substeps, 5)
                    self.assertGreaterEqual(metrics["quality"], 0)
                    self.assertLessEqual(metrics["quality"], 1)
                finally:
                    env.close()

    def test_reproducible_reset_and_different_seeds(self):
        first = CoopEnv(Settings("pursuing"), 1000)
        second = CoopEnv(Settings("pursuing"), 1000)
        other = CoopEnv(Settings("pursuing"), 1001)
        try:
            np.testing.assert_array_equal(first.observation, second.observation)
            self.assertFalse(np.allclose(first.observation, other.observation))
            for _ in range(5):
                a = first.step(np.zeros((10, 2)))[0]
                b = second.step(np.zeros((10, 2)))[0]
                np.testing.assert_array_equal(a, b)
        finally:
            for env in (first, second, other): env.close()

    def test_invalid_actions(self):
        env = CoopEnv(Settings("aggregation"), 1000)
        try:
            for action in (np.zeros((10, 3)), np.full((10, 2), np.nan)):
                with self.assertRaises(ValueError): env.step(action)
        finally:
            env.close()

    def test_all_tasks_admit_valid_geometry(self):
        coverage = np.array([[x, y] for y in (-1.65, 0, 1.65) for x in (-1.65, 0, 1.65)] + [[.8, .8]])
        theta = np.arange(5) * 2 * np.pi / 5
        cluster = .25 * np.column_stack((np.cos(theta), np.sin(theta)))
        positions = dict(aggregation=ring(), flocking=ring(), shaping=shape_targets(),
                         encircling=ring(1), crossing=crossing_targets(), coverage=coverage,
                         exploration=ring(), pursuing=ring(), bridging=bridge_targets(),
                         clustering=np.r_[cluster + [-1, 0], cluster + [1, 0]])
        for task in TASKS:
            with self.subTest(task=task):
                moving = task in {"flocking", "pursuing"}
                velocity = np.tile([.3 if moving else 0, 0], (10, 1))
                metrics = instantaneous(Settings(task), positions[task], velocity, np.zeros(2), velocity[0], np.ones(144))
                self.assertTrue(metrics["raw_success"], metrics)
                self.assertTrue(metrics["instantaneous_success"], metrics)

    def test_degenerate_solutions_fail(self):
        disconnected = np.r_[ring(.2)[:5] + [-1.8, 0], ring(.2)[5:] + [1.8, 0]]
        states = {"aggregation": disconnected, "flocking": ring(.3),
                  "shaping": ring(.01), "bridging": bridge_targets()[:, ::-1],
                  "encircling": np.column_stack((np.cos(np.linspace(0, np.pi, 10)), np.sin(np.linspace(0, np.pi, 10)))),
                  "clustering": ring(.2)}
        for task, p in states.items():
            with self.subTest(task=task):
                m = instantaneous(Settings(task), p, np.zeros_like(p), np.zeros(2), np.zeros(2))
                self.assertFalse(m["instantaneous_success"], m)
                if task in {"aggregation", "flocking", "bridging", "encircling"}:
                    self.assertTrue(m["raw_success"], m)

    def test_procrustes_rigid_not_scale_invariant(self):
        q = shape_targets()
        rotation = np.array([[0, -1], [1, 0]])
        self.assertLess(rigid_error(q @ rotation + [3, -2], q), 1e-6)
        self.assertGreater(rigid_error(q * .02, q), .1)
        self.assertGreater(rigid_error(q[[1, 0, *range(2, 10)]], q), .1)

    def test_success_requires_final_hold_and_crossing_path(self):
        tracker = Tracker(Settings("aggregation", horizon=30))
        for _ in range(20): tracker.update(ring(), np.zeros((10, 2)), np.zeros(2), np.zeros(2))
        self.assertTrue(tracker.summary()["success"])
        tracker.update(ring(2), np.zeros((10, 2)), np.zeros(2), np.zeros(2))
        self.assertFalse(tracker.summary()["success"])
        tracker = Tracker(Settings("crossing", horizon=20))
        for _ in range(20): tracker.update(crossing_targets(), np.zeros((10, 2)), np.zeros(2), np.zeros(2))
        self.assertFalse(tracker.summary()["success"])

    def test_visits_accumulate_and_reset(self):
        tracker = Tracker(Settings("exploration"))
        for _ in range(20): tracker.update(ring(), np.zeros((10, 2)), np.zeros(2), np.zeros(2))
        self.assertLess(tracker.summary()["rho_visit"], .2)
        before = tracker.visited.copy()
        tracker.update(ring() + [1, 1], np.zeros((10, 2)), np.zeros(2), np.zeros(2))
        self.assertTrue((tracker.visited[before]).all())
        self.assertEqual(Tracker(Settings("exploration")).visited.sum(), 0)

    def test_dtw_definition(self):
        path = np.array([[0, 0], [1, 0], [2, 0]])
        self.assertEqual(dtw_distance(path, path), 0)
        self.assertGreater(dtw_distance(path, path + [0, 1]), 0)

    def test_panels_and_configuration_alignment(self):
        from skydiscover.config import Config
        from skydiscover.search.registry import create_database
        import skydiscover.search.route
        self.assertFalse(set(SPLITS["train"]) & set(SPLITS["validation"]))
        self.assertFalse(set(SPLITS["test"]) & set(SPLITS["validation"]))
        self.assertFalse(set(SPLITS["train"]) & set(SPLITS["test"]))
        configs = [configuration(m, "qwen", 42, Path("/tmp/coop_test"), "source", task="aggregation") for m in METHODS]
        for c in configs:
            self.assertEqual(c["llm"], configs[0]["llm"])
            self.assertEqual(c["prompt"], configs[0]["prompt"])
            self.assertEqual(c["coopbench"]["settings"], configs[0]["coopbench"]["settings"])
            self.assertEqual(c["coopbench"]["train_seeds"], configs[0]["coopbench"]["train_seeds"])
            parsed = Config.from_dict(deepcopy(c))
            database = create_database(parsed.search.type, parsed.search.database)
            if c["coopbench"]["method"] == "qd":
                self.assertTrue(database.behavior_descriptor_partition_frozen)
                self.assertEqual(database.get_additional_search_iterations(), 0)

    def test_scalar_and_tuple_rankings_identical(self):
        rng = np.random.default_rng(42)
        for _ in range(100):
            results = []
            for _ in range(2):
                episodes = [dict(success=bool(rng.integers(2)), mean_quality=float(rng.random()),
                                 collision_rate=float(rng.random()), raw_success=False,
                                 descriptors={name: .5 for name in ("dispersion", "motion_alignment", "speed_heterogeneity", "rotation")}) for _ in range(8)]
                results.append(aggregate(episodes))
            scalar = results[0]["combined_score"] > results[1]["combined_score"]
            ordered = tuple(results[0][k] for k in OBJECTIVES) > tuple(results[1][k] for k in OBJECTIVES)
            self.assertEqual(scalar, ordered)

    def test_policy_errors_are_not_rewarded_and_workers_terminate(self):
        broken = "def compute_velocities(observation, step_idx, config):\n    return [0]\n"
        result = isolated_evaluate(broken, Settings("aggregation", horizon=20), [1000], timeout=15)
        self.assertEqual(result["metrics"]["validity"], 0)
        self.assertLess(result["metrics"]["combined_score"], 0)
        loop = "def compute_velocities(observation, step_idx, config):\n    while True: pass\n"
        result = isolated_evaluate(loop, Settings("aggregation", horizon=20), [1000], timeout=3)
        self.assertIn("timeout", result["metrics"]["error"])

    def test_policy_restrictions(self):
        for source in ("import os", "import numpy.random", "open('secret')", "import numpy as np\nnp.load('data')"):
            with self.assertRaises(ValueError): load_policy(source)

    def test_checkpoint_commit_detects_partial_or_changed_files(self):
        from coopbench.storage import atomic, seal_checkpoint, valid_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            atomic(path / "database.json", {"iteration": 3})
            self.assertFalse(valid_checkpoint(path, "source"))
            seal_checkpoint(path, "source", 3)
            self.assertTrue(valid_checkpoint(path, "source"))
            self.assertFalse(valid_checkpoint(path, "other-source"))
            atomic(path / "database.json", {"iteration": 4})
            self.assertFalse(valid_checkpoint(path, "source"))

    def test_real_lidar_and_wall_contact(self):
        env = CoopEnv(Settings("aggregation"), 42)
        try:
            agent = env.env.agents[0]
            agent.set_pos(torch.tensor([2.3, 0.0]), batch_index=0)
            obs = env.env.scenario.observation(agent)[0].numpy()
            self.assertAlmostEqual(float(obs[49]), .2, places=4)
            self.assertGreater(float(obs[55]), 1)
            agent.set_pos(torch.tensor([2.46, 0.0]), batch_index=0)
            env.env.scenario._audit_contacts()
            self.assertGreater(int(env.env.scenario.substep_contacts[0]), 0)
        finally:
            env.close()

    def test_report_rejects_unmatched_budgets(self):
        from coopbench.report import summarize
        from coopbench.storage import atomic
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method, budget in (("ada", 180), ("qd", 200)):
                output = root / method
                cfg = configuration(method, "qwen", 42, output, "source", task="aggregation", total=budget)
                manifest = dict(source_hash="source", config=cfg, total_proposal_slots=budget,
                                initial_hash="initial", splits={"test": [3000]}, packages={},
                                generation_attempts_per_slot=3)
                atomic(output / "manifest.json", manifest)
                atomic(output / "result.json", dict(smoke=False, task="aggregation", algorithm=method,
                       model="qwen", seed=42, completed=budget, selected_iteration=1,
                       test=dict(success_rate=1, mean_quality=1)))
                atomic(output / "test.json", {"result": {"episodes": [{"seed": 3000, "success": True}]}})
            with self.assertRaisesRegex(ValueError, "Unmatched budgets"):
                summarize(root, root / "report")


if __name__ == "__main__":
    unittest.main()
