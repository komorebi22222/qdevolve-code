"""Release boundaries: domain isolation, allowed paper methods and clean archives."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launcher = load("paper_launcher", ROOT / "run.py")
release = load("release_verifier", ROOT / "scripts/verify_package.py")


def options(**kwargs):
    raw = dict(command="run", suite="cooperation", python="/path/to/python", method="QDEvolve",
               task="crossing", variant="full", seed=42, output=Path("/tmp/unused_qdevolve_contract"),
               api_base="http://127.0.0.1:1/v1", embedding_path=None, team_steps=None,
               device="cpu", resume=False, smoke=False, search=False)
    raw.update(kwargs)
    return SimpleNamespace(**raw)


class ReleaseContract(unittest.TestCase):
    def test_import_paths_are_domain_isolated(self):
        for domain in launcher.DOMAINS:
            project, env = launcher.execution_environment(domain)
            self.assertEqual(project, ROOT / "experiments" / domain)
            paths = env["PYTHONPATH"].split(":")
            self.assertEqual(paths[0], str(project))
            self.assertTrue(all(Path(p).is_relative_to(project) for p in paths))

    def test_cooperation_rejects_other_domain_methods(self):
        with self.assertRaises(ValueError):
            launcher.command(options(method="MAPPO"))
        with self.assertRaises(ValueError):
            launcher.command(options(variant="no_history"))

    def test_pursuit_is_one_game_with_both_roles(self):
        argv, project, _ = launcher.command(options(suite="pursuit_escape", method="QDCoevolve", task=None))
        self.assertIn("coevolve", argv)
        self.assertNotIn("crossing", argv)
        self.assertEqual(project.name, "pursuit_escape")
        with self.assertRaises(ValueError):
            launcher.command(options(suite="pursuit_escape", method="QDCoevolve", task="pursuing"))

    def test_competitive_ablation_mapping(self):
        for variant, native in launcher.PURSUIT_VARIANTS.items():
            argv, _, _ = launcher.command(options(suite="pursuit_escape", method="QDCoevolve",
                                                   task=None, variant=variant))
            self.assertIn(native, argv)

    def test_dry_command_has_no_filesystem_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new_run"
            launcher.command(options(output=output))
            self.assertFalse(output.exists())

    def test_archiver_rejects_results_weights_and_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "code.py").write_text("pass\n")
            self.assertEqual(len(release.inventory(root)), 1)
            weight = root / "actor.pt"
            weight.write_bytes(b"not a model")
            with self.assertRaises(ValueError):
                release.inventory(root)
            weight.unlink()
            (root / "outputs").mkdir()
            with self.assertRaises(ValueError):
                release.inventory(root)
            (root / "outputs").rmdir()
            (root / "external.py").symlink_to(root / "code.py")
            with self.assertRaises(ValueError):
                release.inventory(root)


if __name__ == "__main__":
    unittest.main()
