"""Outcome conservation and provenance rejection, without LLM or simulation."""
from collections import Counter
import itertools
from pathlib import Path
import tempfile
import unittest

from suite.panel import MAIN_METHODS, TEST_SEEDS, verify_training
from suite.panel_games import official_tasks, task, views, stats


class PanelContract(unittest.TestCase):
    def test_eight_method_physical_schedule_and_complementarity(self):
        methods = [dict(name=n) for n in MAIN_METHODS]
        officials = [dict(name=f"rule{i}", baseline=True) for i in range(4)]
        official = official_tasks(methods, officials, "test_official", TEST_SEEDS)
        cross = [task("crossplay", seed, *sides) for a, b in itertools.combinations(methods, 2)
                 for seed in TEST_SEEDS[:3] for sides in ((a, b), (b, a))]
        self.assertEqual((len(official), len(cross)), (320, 168))
        counts = Counter()
        rows = []
        for i, game in enumerate(cross):
            counts[game["blue"]["name"]] += 1
            counts[game["red"]["name"]] += 1
            # Synthetic wins and draws exercise both outcome branches.
            rows.append(dict(blue=game["blue"]["name"], red=game["red"]["name"],
                             seed=game["seed"], phase="crossplay",
                             metrics=dict(competition_capture_margin=(i % 3) - 1, combined_score=.1)))
        self.assertEqual(set(counts.values()), {42})
        points = sum(stats(views(rows, n))["points"] * 42 for n in MAIN_METHODS)
        self.assertEqual(points, 168)

    def test_prepared_or_initial_only_run_cannot_be_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "initial_program.py").write_text("class solution: pass\n")
            with self.assertRaises((FileNotFoundError, ValueError)):
                verify_training(run, "QDCoevolve")


if __name__ == "__main__":
    unittest.main()
