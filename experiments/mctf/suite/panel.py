"""Validation selection and the paper's Official + Cross-play evaluation.

All policies are supplied by the caller. No historical policy/result is bundled.
Scene numbers are implementation defaults; the paper specifies panel sizes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import itertools
import json
from pathlib import Path

from controlled_coevo.protocol import officials, reference
from suite.configuration import source_hash
from suite.panel_games import (audit_rows, execute_tasks, official_tasks, stats,
                               task, verify_policy, views)
from suite.storage import atomic_json, digest, file_hash, read_json, records

MAIN_METHODS = ("QDCoevolve", "AdaEvolve", "OpenEvolve", "ShinkaEvolve",
                "IPPO", "MAPPO", "VDN", "QMIX")
MARL = {"IPPO", "MAPPO", "VDN", "QMIX"}
VALIDATION_SEEDS = (2000, 2001, 2002)
TEST_SEEDS = (22100, 22101, 22102, 22103, 22104)
ABLATION_IDENTITIES = {"QDCoevolve": "coevolve", "QDCoevolve_no_mpe": "qd_success_only",
                       "QDCoevolve_no_pilot": "qd_no_pilot", "QDCoevolve_no_history": "qd_no_curriculum"}


def game_config(smoke=False):
    raw = deepcopy(reference("qwen"))
    for key in ("llm", "prompt", "search", "monitor", "controlled_coevo", "qd_feedback"):
        raw.pop(key, None)
    raw["pyquaticus_config"]["default_init"] = False
    if smoke:
        raw["pyquaticus_config"]["max_time"] = 4.0
    return raw


def entry(name, program, canonical_blue_frame):
    path = Path(program).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return dict(name=name, program=str(path), sha256=file_hash(path),
                canonical_blue_frame=bool(canonical_blue_frame))


def discover_candidates(run):
    """Five fixed training snapshots; no test feedback enters this choice."""
    run = Path(run).resolve()
    candidates = []
    for iteration in (0, 30, 60, 90, 100):
        paths = ([run / "initial_program.py"] if iteration == 0 else
                 [run / f"checkpoints/checkpoint_{iteration}/best_program.py"])
        candidates.extend(p for p in paths if p.is_file())
    if not candidates:
        for relative in ("best_program.py", "best/best_program.py"):
            path = run / relative
            if path.is_file():
                candidates.append(path)
    unique = {}
    for path in candidates:
        unique.setdefault(file_hash(path), path)
    if not unique:
        raise ValueError("No training candidates found; supply --candidates with program paths")
    return list(unique.values())


def verify_training(run, method, smoke=False):
    """A successful subprocess exit alone is not proof of a completed search."""
    run = Path(run).resolve()
    manifest_path = run / "manifest.json"
    manifest = read_json(manifest_path)
    if method in MARL:
        import yaml
        config = yaml.safe_load((run / "resolved_config.yaml").read_text())
        last = None
        with (run / "training.jsonl").open() as stream:
            for line in stream:
                if line.strip():
                    last = json.loads(line)
        if (manifest.get("algorithm") != method.lower() or not last or
                last.get("event") != "complete" or
                last.get("environment_steps") != config["total_env_steps"]):
            raise ValueError("MARL training must reach its frozen budget before validation selection")
        return dict(training_manifest=str(manifest_path),
                    training_manifest_sha256=file_hash(manifest_path),
                    training_completion=str(run / "training.jsonl"),
                    training_completion_sha256=file_hash(run / "training.jsonl"),
                    training_seed=manifest["seed"], variant="full")
    from suite.run import validate
    validate(run, manifest)
    status = read_json(run / "status.json")
    expected = manifest["config"]["max_iterations"]
    allowed = {"QDCoevolve": {"coevolve", "qd_full", "qd_success_only", "qd_no_pilot", "qd_no_curriculum"},
               "QDEvolve": {"adaptive_hqd"}, "AdaEvolve": {"ada"}}
    if (method not in allowed or manifest["method"] not in allowed[method] or
            manifest["model"] != "qwen" or manifest["smoke"] != smoke or
            not smoke and expected != 100 or status.get("status") != "completed" or
            status.get("completed") != expected):
        raise ValueError("Validation selection requires a complete, matching frozen training run")
    checkpoint = Path(status["latest_checkpoint"])
    from suite.storage import verify_checkpoint
    if verify_checkpoint(checkpoint, manifest).get("completed") != expected:
        raise ValueError("Final training checkpoint is incomplete")
    return dict(training_manifest=str(manifest_path), training_manifest_sha256=file_hash(manifest_path),
                training_completion=str(run / "status.json"),
                training_completion_sha256=file_hash(run / "status.json"),
                training_seed=manifest["seed"], variant=manifest["method"])


def selection_key(rows, name, success_only=False, multidimensional=True):
    own = views(rows, name)
    if not multidimensional:
        return (sum(r["score"] for r in own) / len(own),)
    wins = sum(r["score"] > 0 for r in own)
    if success_only:
        return (wins,)
    opponent_margins = defaultdict(list)
    for r in own:
        opponent_margins[r["opponent"]].append(r["margin"])
    return (wins, min(sum(v) / len(v) for v in opponent_margins.values()),
            sum(r["margin"] for r in own) / len(own),
            sum((1 if r["role"] == "blue" else -1) *
                r["metrics"]["competition_grab_margin"] for r in own) / len(own),
            sum((1 if r["role"] == "blue" else -1) *
                r["metrics"]["competition_dense_tiebreak"] for r in own) / len(own))


def select(run, method, output=None, candidates_file=None, workers=4, smoke=False,
           success_only=False):
    run = Path(run).resolve()
    training = verify_training(run, method, smoke)
    output = Path(output).resolve() if output else run / "validation_selection"
    if candidates_file:
        f = Path(candidates_file).resolve()
        candidates = [(f.parent / p).resolve() for p in read_json(f)]
    else:
        candidates = discover_candidates(run)
    policies = [entry(f"candidate_{i}", p, method not in MARL)
                for i, p in enumerate(candidates)]
    cfg = game_config(smoke)
    games = official_tasks(policies, officials(cfg), "validation_official", VALIDATION_SEEDS)
    plan = dict(schema="mctf_paper_selection_v1", method=method, source_hash=source_hash(),
                candidates=policies, config=cfg, tasks=games, smoke=smoke,
                success_only=success_only, selection_uses_test=False, training=training)
    manifest = output / "manifest.json"
    if manifest.exists() and read_json(manifest) != plan:
        raise ValueError("Validation inputs changed; choose another output directory")
    atomic_json(manifest, plan)
    rows = execute_tasks(games, cfg, output, workers, digest(plan))
    # Earlier candidate wins exact quality ties. All data here are validation only.
    best = max(enumerate(policies), key=lambda pair:
               (selection_key(rows, pair[1]["name"], success_only,
                              method.startswith("QD")), -pair[0]))[1]
    result = dict(schema="mctf_paper_selected_v1", method=method,
                  program=best["program"], sha256=best["sha256"],
                  canonical_blue_frame=best["canonical_blue_frame"],
                  validation_games=24, validation_seeds=list(VALIDATION_SEEDS),
                  selection_uses_test=False, smoke=smoke, source_hash=source_hash(),
                  selection_manifest=str(manifest), selection_manifest_sha256=file_hash(manifest),
                  **training)
    atomic_json(run / "selected.json", result)
    return result


def verify_selection(selection_path, selected):
    if selected.get("schema") == "mctf_paper_selected_v1":
        if selected.get("source_hash") != source_hash():
            raise ValueError("Selection comes from a different source tree")
        manifest = Path(selected["selection_manifest"])
        if file_hash(manifest) != selected["selection_manifest_sha256"]:
            raise ValueError("Validation selection manifest changed")
        plan = read_json(manifest)
        training = verify_training(Path(plan["training"]["training_manifest"]).parent, selected["method"])
        if training != plan["training"] or any(selected.get(k) != v for k, v in training.items()):
            raise ValueError("Training provenance changed after selection")
        if (plan["source_hash"] != source_hash() or plan.get("smoke") is not False or
                plan["method"] != selected["method"] or
                any(g["phase"] != "validation_official" or g["seed"] not in VALIDATION_SEEDS
                    for g in plan["tasks"])):
            raise ValueError("Selection is not the declared validation-only protocol")
        rows = records(manifest.parent / "matches.jsonl")
        audit_rows(rows, plan["tasks"], fingerprint=digest(plan))
        policies = plan["candidates"]
        if any(len(views(rows, p["name"])) != 24 for p in policies):
            raise ValueError("A candidate does not have all24validationgames")
        best = max(enumerate(policies), key=lambda pair:
                   (selection_key(rows, pair[1]["name"], plan["success_only"],
                                  plan["method"].startswith("QD")), -pair[0]))[1]
        if (best["sha256"], best["program"], best["canonical_blue_frame"]) != (
                selected["sha256"], selected["program"], selected["canonical_blue_frame"]):
            raise ValueError("Selected policy is not the validation winner")
    elif selected["method"] in {"OpenEvolve", "ShinkaEvolve"}:
        from native_baselines.protocol import verify
        from native_baselines.storage import read
        run = selection_path.parent
        manifest = verify(run / "manifest.json")
        status, complete = read(run / "status.json"), read(run / "search_complete.json")
        expected = {"openevolve": "OpenEvolve", "shinkaevolve": "ShinkaEvolve"}[manifest["algorithm"]]
        if (expected != selected["method"] or manifest["iterations"] != 100 or
                complete.get("slots_attempted") != 100 or
                status.get("status") != "validation_selected" or selected.get("iterations") != 100):
            raise ValueError("Native search/selection has not completed its paper budget")
        cached = [read(p) for p in (run / "evaluations/validation").glob("*.json")]
        matching = [r for r in cached if r.get("candidate") == selected["validation_candidate"]]
        if (len(matching) != 1 or matching[0]["metrics"] != selected["validation"] or
                file_hash(matching[0]["program"]) != selected["sha256"] or
                manifest["task"]["panels"]["validation"] != list(VALIDATION_SEEDS)):
            raise ValueError("Native validation evidence does not match the selected policy")
    else:
        raise ValueError("Unknown validation selection schema")


def selected_entries(path, ablation=False):
    path = Path(path).resolve()
    listed = read_json(path)
    if not isinstance(listed, list) or not listed:
        raise ValueError("Entries must be a nonempty JSON list of name/selected records")
    result, selections = [], {}
    for item in listed:
        selection_path = (path.parent / item["selected"]).resolve()
        selected = read_json(selection_path)
        if (selected.get("validation_games") != 24 or
                selected.get("selection_uses_test") is not False or selected.get("smoke")):
            raise ValueError("Every policy must come from a formal 24-game validation selection")
        verify_selection(selection_path, selected)
        if not ablation and selected.get("method") != item["name"]:
            raise ValueError("Method identity differs from its validation selection")
        if not ablation and item["name"] == "QDCoevolve" and selected.get("variant") not in {"coevolve", "qd_full"}:
            raise ValueError("An ablated configuration cannot impersonate full QDCoevolve")
        if ablation and (selected.get("method") != "QDCoevolve" or
                         ABLATION_IDENTITIES.get(item["name"]) != selected.get("variant")):
            raise ValueError("Ablation identity differs from its frozen training configuration")
        policy = entry(item["name"], selected["program"], selected["canonical_blue_frame"])
        if policy["sha256"] != selected["sha256"]:
            raise ValueError("Selected policy changed")
        result.append(policy)
        selections[str(selection_path)] = file_hash(selection_path)
    if len({p["name"] for p in result}) != len(result):
        raise ValueError("Duplicate method names")
    return result, selections


def freeze(entries_file, output, reference_panel=None):
    policies, selections = selected_entries(entries_file, bool(reference_panel))
    cfg = game_config()
    peers, parent_hash = None, None
    if reference_panel:
        path = Path(reference_panel).resolve()
        parent = read_json(path)
        verify_plan(parent)
        if parent.get("closed_pool") is not True:
            raise ValueError("Ablations require the complete main eight-method panel")
        peers = [p for p in parent["entries"] if p["name"] != "QDCoevolve"]
        parent_hash = file_hash(path)
        if {p["name"] for p in policies} & {p["name"] for p in peers}:
            raise ValueError("Ablation names collide with main baseline opponents")
    elif {p["name"] for p in policies} != set(MAIN_METHODS):
        raise ValueError("The main closed pool requires exactly the paper's eight methods")
    games = official_tasks(policies, officials(cfg), "test_official", TEST_SEEDS)
    if peers is None:
        games += [task("crossplay", seed, *sides)
                  for a, b in itertools.combinations(policies, 2)
                  for seed in TEST_SEEDS[:3] for sides in ((a, b), (b, a))]
    else:
        games += [task("crossplay", seed, *sides) for a in policies for b in peers
                  for seed in TEST_SEEDS[:3] for sides in ((a, b), (b, a))]
    plan = dict(schema="mctf_paper_panel_v1", source_hash=source_hash(), config=cfg,
                entries=policies, peers=peers, tasks=games, closed_pool=peers is None,
                selections=selections, reference_panel_sha256=parent_hash,
                official_scenes=list(TEST_SEEDS), crossplay_scenes=list(TEST_SEEDS[:3]),
                points="capture margin: win=1, draw=.5, loss=0; pooled has denominator82")
    output = Path(output).resolve()
    path = output / "manifest.json"
    if path.exists() and read_json(path) != plan:
        raise ValueError("Frozen panel changed; choose another output directory")
    atomic_json(path, plan)
    return plan


def verify_plan(plan):
    if plan.get("schema") != "mctf_paper_panel_v1" or plan["source_hash"] != source_hash():
        raise ValueError("Panel source/protocol changed")
    for path, sha in plan["selections"].items():
        if file_hash(path) != sha:
            raise ValueError("A validation selection record changed")
    for policy in plan["entries"] + (plan.get("peers") or []):
        verify_policy(policy)


def report(output):
    output = Path(output).resolve()
    plan = read_json(output / "manifest.json")
    verify_plan(plan)
    rows = records(output / "matches.jsonl")
    audit_rows(rows, plan["tasks"], fingerprint=digest(plan))
    table = []
    cross_points, cross_appearances = 0., 0
    for policy in plan["entries"]:
        own = views(rows, policy["name"])
        off = stats([r for r in own if r["phase"] == "test_official"])
        cross = stats([r for r in own if r["phase"] == "crossplay"])
        pooled = stats(own)
        if (off["games"], cross["games"], pooled["games"]) != (40, 42, 82):
            raise ValueError("Each selected policy must have 40 Official + 42 Cross-play games")
        cross_points += cross["wins"] + .5 * cross["draws"]
        cross_appearances += cross["games"]
        table.append(dict(method=policy["name"], official=100 * off["points"],
                          crossplay=100 * cross["points"], pooled=100 * pooled["points"]))
    if plan["closed_pool"] and cross_points != cross_appearances / 2:
        raise ValueError("Closed-pool Cross-play points must average exactly50%")
    summary = dict(complete=True, closed_pool=plan["closed_pool"], physical_games=len(rows),
                   crossplay_points=cross_points, crossplay_appearances=cross_appearances,
                   results=table)
    atomic_json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("method", "official", "crossplay", "pooled"))
        writer.writeheader(); writer.writerows(table)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--method", required=True)
    s.add_argument("--candidates", type=Path)
    s.add_argument("--output", type=Path)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--success-only", action="store_true")
    s.add_argument("--smoke", action="store_true")
    s = sub.add_parser("freeze")
    s.add_argument("--entries", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--reference-panel", type=Path)
    for verb in ("run", "report"):
        s = sub.add_parser(verb)
        s.add_argument("--output", type=Path, required=True)
        if verb == "run":
            s.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "select":
        result = select(args.run, args.method, args.output, args.candidates, args.workers,
                        args.smoke, args.success_only)
    elif args.command == "freeze":
        result = freeze(args.entries, args.output, args.reference_panel)
        result = dict(frozen=True, physical_games=len(result["tasks"]), closed_pool=result["closed_pool"])
    else:
        if args.command == "run":
            plan = read_json(args.output / "manifest.json")
            verify_plan(plan)
            execute_tasks(plan["tasks"], plan["config"], args.output, args.workers, digest(plan))
        result = report(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
