"""Frozen, same-seed Official + Cross-play evaluation of the unified game.

Freeze input: {"runs": [{"method": "coevolve", "seed": 42, "run": "/new/run"}, ...]}.
Each completed run must contain manifest.json, complete.json, and both
runner/selected.json and pursuer/selected.json. No directory discovery, policy
selection, or historical-policy import occurs here. Every requested seed must
have all eight main methods. `freeze`, `run`, and `report` are separate commands.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import fcntl
import csv
import io
import itertools
import json
import math
import os
from pathlib import Path
import statistics
from typing import Any

from vmas_suite import VERSION
from vmas_suite.environment import Task, task_config
from vmas_suite.policies import rule_specs
from vmas_suite.storage import atomic, digest, file_hash, read, source_hash

SCHEMA = "unified_pursuit_escape_common_panel_v1"
METHODS = ("coevolve", "ada", "openevolve", "shinkaevolve", "ippo", "mappo", "vdn", "qmix")
ROLES = ("runner", "pursuer")
OFFICIAL_SEEDS = tuple(range(22100, 22105))
CROSSPLAY_SEEDS = tuple(range(22100, 22103))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _task_dict(task):
    value = asdict(task) if is_dataclass(task) else deepcopy(task)
    _require(value.get("name") == "pursuit_escape", "Only the new unified task is permitted")
    _require(value.get("escape_mode") in {"survival", "extraction"}, "Explicit unified escape_mode required")
    _require(type(value.get("horizon")) is int and value["horizon"] > 0, "Positive horizon required")
    return value


def member_id(method, seed):
    return f"{method}/seed{seed}"


def verify_policy(spec, role, run=None):
    _require(spec.get("role") == role and "rule" not in spec, "Selected policies must have the requested role")
    _require(bool(spec.get("name")), "Policy name required")
    path = Path(spec["program"]).resolve()
    if run is not None:
        _require(path.is_relative_to(Path(run).resolve()), "Selected policy must belong to its new run")
    _require(path.is_file() and file_hash(path) == spec.get("sha256"), f"Policy changed: {path}")


def load_entries(runs, task, source):
    """Load explicit completed selections; reject old task/version/source runs."""
    task = _task_dict(task)
    entries = []
    for item in runs:
        method, seed = item["method"], item["seed"]
        path = Path(item["run"]).resolve()
        manifest = read(path / "manifest.json")
        complete = read(path / "complete.json")
        _require(isinstance(manifest, dict) and isinstance(complete, dict), f"Incomplete run: {path}")
        _require(manifest.get("version") == VERSION and manifest.get("task") == task,
                 f"Run is not this unified environment/version: {path}")
        _require(manifest.get("source_hash") == source and manifest.get("smoke") is False,
                 f"Run source differs or is a smoke run: {path}")
        _require(manifest.get("method", manifest.get("algorithm")) == method and manifest.get("seed") == seed,
                 f"Run method/seed differs: {path}")
        _require(complete.get("manifest") == manifest, f"Completion is not bound to this manifest: {path}")
        imported = manifest.get("evaluation_only_import", False)
        _require(imported is False, "Code-only release accepts newly trained selected policies only")
        _require(type(imported) is bool, "Import provenance flag must be explicit boolean")
        provenance = deepcopy(manifest.get("provenance", {}))
        if imported:
            _require(isinstance(provenance, dict) and provenance.get("source_task") == "escaping",
                     "Only explicitly audited legacy escaping representatives may be imported")
        inputs = {str(path / name): file_hash(path / name) for name in ("manifest.json", "complete.json")}
        roles = {}
        for role in ROLES:
            selected_path = path / role / "selected.json"
            selected = read(selected_path)
            _require(isinstance(selected, dict) and isinstance(selected.get("policy"), dict),
                     f"Missing explicit selected policy: {selected_path}")
            verify_policy(selected["policy"], role, path)
            if selected["policy"].get("config_adapter"):
                _require(imported and selected["policy"]["config_adapter"] == "v2_escaping",
                         "Legacy configuration adapters require an explicit escaping-only import")
            roles[role] = deepcopy(selected["policy"])
            roles[role]["program"] = str(Path(roles[role]["program"]).resolve())
            inputs[str(selected_path)] = file_hash(selected_path)
        entries.append(dict(method=method, seed=seed, roles=roles, run=str(path), input_sha256=inputs,
                            evaluation_only_import=imported, provenance=provenance,
                            interpretation=manifest.get("interpretation", "New unified-environment training run")))
    return entries


def build_manifest(entries, task, source, *, methods=METHODS,
                   official_seeds=OFFICIAL_SEEDS, crossplay_seeds=CROSSPLAY_SEEDS):
    """Pure schedule construction. A physical cross-play game serves both members."""
    task = _task_dict(task)
    methods = tuple(methods)
    _require(len(methods) >= 2 and len(set(methods)) == len(methods), "Distinct methods required")
    _require(set(methods) <= set(METHODS), "Unknown main-panel method")
    for values in (official_seeds, crossplay_seeds):
        _require(values and len(values) == len(set(values)) and all(type(s) is int and s >= 0 for s in values),
                 "Unique nonnegative scene seeds required")
    entries = deepcopy(list(entries))
    _require(entries, "No selected members")
    seen = set()
    for entry in entries:
        method, seed = entry["method"], entry["seed"]
        _require(method in methods and type(seed) is int and seed >= 0, "Invalid method/evolution seed")
        key = member_id(method, seed)
        _require(key not in seen, "Duplicate method/evolution seed member")
        seen.add(key)
        _require(set(entry["roles"]) == set(ROLES), "Both selected role policies required")
        for role in ROLES:
            _require(entry["roles"][role].get("role") == role and "rule" not in entry["roles"][role],
                     "Selected member has invalid role or a rule baseline")
        entry["id"] = key
    seeds = sorted({entry["seed"] for entry in entries})
    for seed in seeds:
        _require({e["method"] for e in entries if e["seed"] == seed} == set(methods),
                 f"Incomplete same-seed method pool: {seed}")
    entries.sort(key=lambda e: (e["seed"], methods.index(e["method"])))
    officials = {role: rule_specs(role) for role in ROLES}
    _require(all(len(v) == 4 for v in officials.values()), "Exactly four fixed officials per role required")
    fixtures = []

    def fixture(phase, training_seed, scene_seed, runner, pursuer, runner_member=None, pursuer_member=None):
        value = dict(phase=phase, evolution_seed=training_seed, seed=scene_seed,
                     runner=deepcopy(runner), pursuer=deepcopy(pursuer),
                     runner_member=runner_member, pursuer_member=pursuer_member,
                     source_hash=source, task_hash=digest(task), schema=SCHEMA)
        fixtures.append(dict(value, id=digest(value)))

    for entry in entries:
        for role in ROLES:
            other = "pursuer" if role == "runner" else "runner"
            for opponent in officials[other]:
                for seed in official_seeds:
                    specs = {role: entry["roles"][role], other: opponent}
                    members = {role + "_member": entry["id"]}
                    fixture("official", entry["seed"], seed, **specs, **members)
    for seed in seeds:
        pool = [e for e in entries if e["seed"] == seed]
        for left, right in itertools.combinations(pool, 2):
            for scene in crossplay_seeds:
                for runner, pursuer in ((left, right), (right, left)):
                    fixture("crossplay", seed, scene, runner["roles"]["runner"], pursuer["roles"]["pursuer"],
                            runner["id"], pursuer["id"])
    payload = dict(schema=SCHEMA, version=VERSION, task=task, source_hash=source,
                   methods=list(methods), evolution_seeds=seeds, entries=entries, officials=officials,
                   official_seeds=list(official_seeds), crossplay_seeds=list(crossplay_seeds), fixtures=fixtures,
                   protocol=dict(points="terminal role win=1, loss=0; draw formula=0.5, but both current rules have no draws",
                                 aggregation="equal scored appearances; pooled is not a 50/50 phase mean",
                                 crossplay="different methods within the same evolution seed, both role directions",
                                 physical_game_count=len(fixtures),
                                 official_per_member=2 * 4 * len(official_seeds),
                                 crossplay_per_member=2 * (len(methods) - 1) * len(crossplay_seeds)))
    _require(len(fixtures) == len({f["id"] for f in fixtures}), "Duplicate fixture identity")
    return dict(payload, manifest_id=digest(payload))


def verify_manifest(manifest, *, check_files=True, check_source=True):
    payload = {k: v for k, v in manifest.items() if k != "manifest_id"}
    _require(manifest.get("schema") == SCHEMA and manifest.get("version") == VERSION,
             "Wrong panel schema/version")
    _require(manifest.get("manifest_id") == digest(payload), "Panel manifest fingerprint changed")
    rebuilt = build_manifest(manifest["entries"], manifest["task"], manifest["source_hash"],
                             methods=manifest["methods"], official_seeds=manifest["official_seeds"],
                             crossplay_seeds=manifest["crossplay_seeds"])
    _require(rebuilt == manifest, "Panel fixtures or protocol changed")
    if check_source:
        _require(source_hash() == manifest["source_hash"], "Evaluation source changed")
        _require(asdict(task_config("pursuit_escape")) == manifest["task"], "Unified environment changed")
    if check_files:
        for entry in manifest["entries"]:
            for role in ROLES:
                verify_policy(entry["roles"][role], role, entry.get("run"))
            for path, expected in entry.get("input_sha256", {}).items():
                _require(file_hash(path) == expected, f"Selected-run provenance changed: {path}")


def freeze(runs_file, output):
    task = task_config("pursuit_escape")
    source = source_hash()
    supplied = read(runs_file)
    _require(isinstance(supplied, dict) and isinstance(supplied.get("runs"), list), "Expected a runs list")
    manifest = build_manifest(load_entries(supplied["runs"], task, source), task, source)
    verify_manifest(manifest)
    output = Path(output).resolve()
    for entry in manifest["entries"]:
        run = Path(entry["run"])
        _require(not output.is_relative_to(run) and not run.is_relative_to(output), "Panel must be separate from training runs")
    existing = read(output / "manifest.json")
    _require(existing is None or existing == manifest, "Frozen panel differs; use a new output directory")
    atomic(output / "manifest.json", manifest)
    return manifest


def _finite_json(value):
    if isinstance(value, float):
        _require(math.isfinite(value), "Nonfinite match measurement")
    elif isinstance(value, dict):
        for child in value.values():
            _finite_json(child)
    elif isinstance(value, list):
        for child in value:
            _finite_json(child)


def terminal_points(result, task):
    """Validate the terminal game semantics before deriving complementary points."""
    _finite_json(result)
    outcome, event, steps = result["outcome"], result["terminal_event"], result["steps"]
    _require(type(outcome) is int and outcome in (1, 2, 3), "Missing/invalid terminal outcome")
    _require(event == {1: "capture", 2: "extraction", 3: "timeout"}[outcome], "Terminal event/outcome mismatch")
    _require(type(steps) is int and 1 <= steps <= task["horizon"], "Invalid terminal step")
    _require(outcome != 3 or steps == task["horizon"], "Timeout before the horizon")
    wins = {role: result["roles"][role]["win"] for role in ROLES}
    _require(all(type(v) is bool for v in wins.values()) and sum(wins.values()) == 1,
             "Unified rules require exactly one terminal winner; no synthetic draws")
    runner_win = outcome == 2 or (outcome == 3 and task["escape_mode"] == "survival")
    _require(wins["runner"] == runner_win, "Role winner disagrees with unified terminal rules")
    _require(not (outcome == 2 and task["escape_mode"] == "survival"), "Survival task cannot extract")
    return {role: 1.0 if wins[role] else 0.0 for role in ROLES}


def make_record(manifest, fixture, result):
    _require(result.get("seed") == fixture["seed"], "Result scene seed differs")
    for role in ROLES:
        _require(result.get(role) == fixture[role]["name"], "Result policy identity differs")
    initial = result.get("initial_state_hash")
    _require(isinstance(initial, str) and len(initial) == 64 and all(c in "0123456789abcdef" for c in initial),
             "Initial-state hash required")
    if "initial_state" in result:
        _require(digest(result["initial_state"]) == initial, "Initial-state payload/hash mismatch")
    terminal_points(result, manifest["task"])
    payload = dict(manifest_id=manifest["manifest_id"], fixture_id=fixture["id"],
                   fixture=deepcopy(fixture), result=deepcopy(result))
    return dict(payload, record_hash=digest(payload))


def validate_record(manifest, fixture, record):
    _require(record == make_record(manifest, fixture, record["result"]), "Cache key, fixture, or result fingerprint changed")


def audit_records(manifest, rows, *, complete=True):
    fixtures = {f["id"]: f for f in manifest["fixtures"]}
    seen, initial = set(), {}
    for row in rows:
        key = row.get("fixture_id")
        _require(key in fixtures and key not in seen, "Unknown or duplicate fixture result")
        seen.add(key)
        fixture = fixtures[key]
        validate_record(manifest, fixture, row)
        seed, state = fixture["seed"], row["result"]["initial_state_hash"]
        _require(initial.setdefault(seed, state) == state, "Unpaired initial states across methods/roles/seeds")
    if complete:
        _require(seen == set(fixtures), f"Incomplete panel: {len(seen)}/{len(fixtures)} physical games")
    return initial


def _statistics(appearances):
    _require(appearances, "Empty scored appearance group")
    points = [a["points"] for a in appearances]
    wins, draws, losses = (points.count(1.0), points.count(0.5), points.count(0.0))
    return dict(games=len(points), wins=wins, draws=draws, losses=losses,
                win_rate=wins / len(points), points=(wins + 0.5 * draws) / len(points),
                terminal_events=dict(Counter(a["result"]["terminal_event"] for a in appearances)),
                mean_steps=statistics.mean(a["result"]["steps"] for a in appearances),
                total_steps=sum(a["result"]["steps"] for a in appearances),
                fixture_ids=[a["fixture_id"] for a in appearances])


def summarize(manifest, rows):
    rows = sorted(rows, key=lambda row: row["fixture_id"])
    initial = audit_records(manifest, rows)
    appearances = defaultdict(list)
    for row in rows:
        fixture, result = row["fixture"], row["result"]
        points = terminal_points(result, manifest["task"])
        for role in ROLES:
            member = fixture[role + "_member"]
            if member is not None:
                other = "pursuer" if role == "runner" else "runner"
                appearances[member].append(dict(fixture_id=fixture["id"], role=role, phase=fixture["phase"],
                                                opponent=fixture[other + "_member"] or fixture[other]["name"],
                                                points=points[role], result=result))
    members = []
    for entry in manifest["entries"]:
        own = appearances[entry["id"]]
        phases = {phase: _statistics([a for a in own if a["phase"] == phase]) for phase in ("official", "crossplay")}
        for phase in phases:
            _require(phases[phase]["games"] == manifest["protocol"][phase + "_per_member"], "Appearance coverage differs")
        by_role = {role: dict(overall=_statistics([a for a in own if a["role"] == role]),
                              **{phase: _statistics([a for a in own if a["role"] == role and a["phase"] == phase])
                                 for phase in phases}) for role in ROLES}
        opponents = {phase: {name: _statistics([a for a in own if a["phase"] == phase and a["opponent"] == name])
                            for name in sorted({a["opponent"] for a in own if a["phase"] == phase})} for phase in phases}
        members.append(dict(id=entry["id"], method=entry["method"], seed=entry["seed"],
                            **phases, pooled=_statistics(own), by_role=by_role, by_opponent=opponents,
                            run=entry.get("run"), evaluation_only_import=entry.get("evaluation_only_import", False),
                            provenance=entry.get("provenance", {}), interpretation=entry.get("interpretation"),
                            selection_input_sha256=entry.get("input_sha256", {})))
    for seed in manifest["evolution_seeds"]:
        for phase in ("official", "crossplay", "pooled"):
            ordered = sorted((m for m in members if m["seed"] == seed),
                             key=lambda m: (-m[phase]["points"], m["method"]))
            previous, rank = None, 0
            for index, member in enumerate(ordered, 1):
                if member[phase]["points"] != previous:
                    rank = index
                member[phase + "_rank"] = rank
                previous = member[phase]["points"]
    members.sort(key=lambda m: (m["seed"], m["pooled_rank"], m["method"]))
    methods = []
    for method in manifest["methods"]:
        selected = [m for m in members if m["method"] == method]
        metrics = {}
        for phase in ("official", "crossplay", "pooled"):
            values = [m[phase]["points"] for m in selected]
            metrics[phase] = dict(mean_points=statistics.mean(values),
                                  sample_std=statistics.stdev(values) if len(values) > 1 else None)
        methods.append(dict(method=method, seeds=manifest["evolution_seeds"], **metrics))
    seed_panels = []
    for seed in manifest["evolution_seeds"]:
        selected = [row for row in rows if row["fixture"]["evolution_seed"] == seed]
        phase_counts = Counter(row["fixture"]["phase"] for row in selected)
        seed_panels.append(dict(seed=seed, physical_games=len(selected),
                                physical_games_by_phase=dict(phase_counts),
                                scored_appearances=phase_counts["official"] + 2 * phase_counts["crossplay"],
                                initial_state_hashes={str(row["fixture"]["seed"]): row["result"]["initial_state_hash"]
                                                      for row in selected},
                                games_by_scene_seed=dict(Counter(str(row["fixture"]["seed"]) for row in selected))))
    return dict(schema=SCHEMA, manifest_id=manifest["manifest_id"], complete=True,
                physical_games=len(rows), scored_appearances=sum(len(v) for v in appearances.values()),
                initial_state_hashes=initial, seed_panels=seed_panels, members=members, methods=methods,
                aggregation="Equal game weights within each member; equal evolution-seed weights for method means. Sample SD is across evolution seeds.",
                scoring="Only terminal role wins determine points. Raw diagnostics are retained in the immutable cache.")


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_summary(output, summary):
    """One exporter for run/resume and explicit report regeneration."""
    output = Path(output)
    atomic(output / "summary.json", summary)
    flat = []
    for member in summary["members"]:
        row = {key: member[key] for key in ("method", "seed", "official_rank", "crossplay_rank", "pooled_rank",
                                             "evaluation_only_import")}
        row.update(run=member.get("run"), interpretation=member.get("interpretation"),
                   provenance_json=json.dumps(member.get("provenance", {}), sort_keys=True))
        for phase in ("official", "crossplay", "pooled"):
            row.update({phase + "_" + key: member[phase][key]
                        for key in ("points", "games", "wins", "draws", "losses", "mean_steps")})
        for role in ROLES:
            for phase in ("official", "crossplay", "overall"):
                row.update({role + "_" + phase + "_" + key: member["by_role"][role][phase][key]
                            for key in ("points", "games", "wins", "draws", "losses")})
        flat.append(row)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(flat[0]))
    writer.writeheader()
    writer.writerows(flat)
    _atomic_text(output / "summary.csv", buffer.getvalue())
    imported = sum(m["evaluation_only_import"] for m in summary["members"])
    lines = ["# Unified pursuit–escape: Official + Cross-play", "",
             f"Complete: {summary['physical_games']} physical games, {summary['scored_appearances']} scored appearances.",
             f"Paired initial-state audit: {len(summary['initial_state_hashes'])} scenario seeds; hashes match across methods, roles and evolution seeds.",
             "Points = (wins + 0.5 × draws) / games. Current environment rules have no draws. Pooled points weight every appearance equally.",
             "Rankings use pooled points within each evolution seed. Equal points share rank; dense scores and speed do not break ties.", ""]
    if imported:
        lines += [f"{imported} members are explicit evaluation-only imports of frozen legacy escaping representatives. They were reevaluated in the unified environment, not retrained. Full selection provenance is retained in summary.json/CSV.", ""]
    for seed in summary["seed_panels"]:
        counts = seed["physical_games_by_phase"]
        lines.append(f"Evolution seed {seed['seed']}: {counts['official']} Official + {counts['crossplay']} Cross-play physical games; "
                     f"{seed['scored_appearances']} appearances; {len(seed['initial_state_hashes'])} paired scene hashes.")
    lines.append("")
    lines += ["| Seed | Rank | Method | Official points | Cross-play points | Pooled points | W/D/L | Runner points | Pursuer points |",
              "|---:|---:|---|---:|---:|---:|---|---:|---:|"]
    for member in summary["members"]:
        pooled = member["pooled"]
        lines.append(f"| {member['seed']} | {member['pooled_rank']} | {member['method']} | "
                     f"{member['official']['points']:.2%} | {member['crossplay']['points']:.2%} | {pooled['points']:.2%} | "
                     f"{pooled['wins']}/{pooled['draws']}/{pooled['losses']} | "
                     f"{member['by_role']['runner']['overall']['points']:.2%} | {member['by_role']['pursuer']['overall']['points']:.2%} |")
    lines += ["", "Method means average the independently evaluated evolution-seed panels equally. Sample standard deviations are across evolution seeds; a single selected representative supplies no evolution-seed uncertainty estimate.", "",
              "| Method | Evolution seeds | Official mean | Cross-play mean | Pooled mean | Pooled sample SD |",
              "|---|---|---:|---:|---:|---:|"]
    for method in summary["methods"]:
        deviation = method["pooled"]["sample_std"]
        std = "—" if deviation is None else f"{deviation:.2%}"
        lines.append(f"| {method['method']} | {', '.join(map(str, method['seeds']))} | {method['official']['mean_points']:.2%} | "
                     f"{method['crossplay']['mean_points']:.2%} | {method['pooled']['mean_points']:.2%} | {std} |")
    lines += ["", "Raw per-game role metrics, terminal events, steps and trajectory diagnostics remain in cache/. Fixture and policy identities are sealed in manifest.json.", ""]
    _atomic_text(output / "REPORT.md", "\n".join(lines))


def read_cache(manifest, output):
    cache = Path(output) / "cache"
    fixtures = {f["id"]: f for f in manifest["fixtures"]}
    rows = []
    for path in sorted(cache.glob("*.json")):
        _require(path.stem in fixtures, f"Unknown cached fixture: {path.name}")
        row = read(path)
        validate_record(manifest, fixtures[path.stem], row)
        rows.append(row)
    audit_records(manifest, rows, complete=False)
    return rows


def _play_part(task, fixtures, timeout):
    from vmas_suite.experiments import isolated_fixtures
    return isolated_fixtures(Task(**task), fixtures, timeout=timeout)


def run(output, *, workers=4, batch_size=8, timeout=240):
    _require(type(workers) is int and 1 <= workers <= 8, "Use 1..8 bounded workers")
    _require(type(batch_size) is int and 1 <= batch_size <= 16, "Use batches of 1..16 games")
    _require(0 < timeout <= 1800, "Invalid per-batch timeout")
    output = Path(output).resolve()
    manifest = read(output / "manifest.json")
    _require(manifest is not None, "Freeze the selected panel before running")
    verify_manifest(manifest)
    with (output / "panel.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Re-establish completion from validated cache, never trust an old flag.
        for name in ("summary.json", "summary.csv", "REPORT.md", "complete.json"):
            if (output / name).exists():
                (output / name).unlink()
        rows = []
        try:
            rows = read_cache(manifest, output)
            done = {r["fixture_id"] for r in rows}
            pending = [f for f in manifest["fixtures"] if f["id"] not in done]
            atomic(output / "status.json", dict(status="running", completed=len(rows), total=len(manifest["fixtures"])))
            parts = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_play_part, manifest["task"], part, timeout): part for part in parts}
                try:
                    for future in as_completed(futures):
                        part = futures[future]
                        results, cost = future.result()
                        _require(len(results) == len(part), "Incomplete worker batch")
                        additions = [make_record(manifest, fixture, result) for fixture, result in zip(part, results)]
                        audit_records(manifest, rows + additions, complete=False)
                        verify_manifest(manifest)
                        for record in additions:
                            atomic(output / "cache" / (record["fixture_id"] + ".json"), record)
                        rows.extend(additions)
                        batch_ids = [f["id"] for f in part]
                        atomic(output / "batch_costs" / (digest(batch_ids) + ".json"),
                               dict(manifest_id=manifest["manifest_id"], fixture_ids=batch_ids, cost=cost))
                        atomic(output / "status.json", dict(status="running", completed=len(rows),
                                                             total=len(manifest["fixtures"]), last_batch_cost=cost))
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
            verify_manifest(manifest)
            result = summarize(manifest, rows)
            write_summary(output, result)
            atomic(output / "complete.json", dict(manifest_id=manifest["manifest_id"], summary_hash=digest(result)))
            atomic(output / "status.json", dict(status="complete", completed=len(rows), total=len(rows)))
            return result
        except BaseException as error:
            atomic(output / "status.json", dict(status="incomplete", completed=len(rows),
                                                 total=len(manifest["fixtures"]), error=repr(error)))
            raise


def report(output):
    output = Path(output)
    manifest = read(output / "manifest.json")
    verify_manifest(manifest)
    result = summarize(manifest, read_cache(manifest, output))
    verify_manifest(manifest)
    write_summary(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze_cli = sub.add_parser("freeze")
    freeze_cli.add_argument("--runs-file", type=Path, required=True)
    for command in (freeze_cli, sub.add_parser("run"), sub.add_parser("report")):
        command.add_argument("--output", type=Path, required=True)
        if command.prog.endswith(" run"):
            command.add_argument("--workers", type=int, default=4)
            command.add_argument("--batch-size", type=int, default=8)
            command.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze(args.runs_file, args.output)
        print(json.dumps({"manifest_id": result["manifest_id"], "physical_games": len(result["fixtures"])}))
    elif args.command == "run":
        result = run(args.output, workers=args.workers, batch_size=args.batch_size, timeout=args.timeout)
        print(json.dumps(result["methods"], indent=2))
    else:
        print(json.dumps(report(args.output)["methods"], indent=2))


if __name__ == "__main__":
    main()
