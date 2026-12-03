"""Frozen external-peer evaluation for four single-factor QD conditions.

Input: {"runs": [{"variant": "qd_full", "seed": 42, "run": "/new/run"}, ...]}.
All four conditions are mandatory for every explicitly selected training seed.
The implementation-default training seed is 42; explicit nonnegative seeds are accepted. References are
the seven non-Coevolve methods from the explicitly supplied frozen v3 panel.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
import csv
import fcntl
import io
import json
from pathlib import Path
import statistics

from vmas_suite import VERSION
from vmas_suite.budget import TOTAL_SLOTS, PILOT_SLOTS, STAGE_TARGETS
from vmas_suite import common_panel as common
from vmas_suite.environment import task_config
from vmas_suite.policies import rule_specs
from vmas_suite.storage import atomic, digest, file_hash, read, source_hash

SCHEMA = "unified_pursuit_escape_ablation_panel_v1"
VARIANTS = ("qd_full", "qd_success_only", "qd_no_pilot", "qd_no_curriculum")
SEEDS = (42,)
PEER_METHODS = tuple(method for method in common.METHODS if method != "coevolve")
ROLES = common.ROLES
PHASES = ("official", "crossplay", "pooled")
require = common._require


def member_id(variant, seed):
    return f"{variant}/seed{seed}"


def load_entries(items, task, source):
    """Accept only newly trained complete ablation runs; never select on test."""
    entries = []
    for item in items:
        variant = item.get("variant", item.get("method"))
        require(variant in VARIANTS and item.get("method", variant) == variant, "Invalid/conflicting condition")
        seed = item["seed"]
        require(type(seed) is int and seed >= 0, "Expected a nonnegative training seed")
        directory = Path(item["run"]).resolve()
        metadata, complete = read(directory / "manifest.json"), read(directory / "complete.json")
        require(isinstance(metadata, dict) and isinstance(complete, dict), f"Incomplete run: {directory}")
        require(metadata.get("version") == VERSION and metadata.get("task") == task,
                "Run has a different version/environment")
        require(metadata.get("source_hash") == source and metadata.get("smoke") is False,
                "Run source differs or run is a smoke test")
        require(not metadata.get("mock", False) and not metadata.get("mock_llm", False), "Mock training is ineligible")
        require(metadata.get("evaluation_only_import", False) is False and
                metadata.get("training_completed_here", True) is True, "Historical imports are ineligible as conditions")
        require(metadata.get("variant", metadata.get("method")) == variant and metadata.get("seed") == seed,
                "Condition/seed differs from training manifest")
        require(metadata.get("method", variant) == variant, "Conflicting manifest method/condition")
        pilot = 0 if variant == "qd_no_pilot" else PILOT_SLOTS
        require(metadata.get("total", metadata.get("slots_per_role")) == TOTAL_SLOTS,
                "Each role must have 100 proposal slots")
        require(metadata.get("pilot") == pilot and
                metadata.get("formal_slots_per_role") == TOTAL_SLOTS - pilot and
                metadata.get("stage_targets") == list(STAGE_TARGETS),
                "Run pilot/formal budget or stage boundaries differ")
        require(complete.get("manifest") == metadata, "Completion does not bind the training manifest")
        inputs = {str(directory / name): file_hash(directory / name) for name in ("manifest.json", "complete.json")}
        roles, selections = {}, {}
        for role in ROLES:
            path = directory / role / "selected.json"
            selected = read(path)
            require(isinstance(selected, dict) and isinstance(selected.get("policy"), dict), "Missing selected role policy")
            require(not selected.get("evaluation_only_import", False), "Historical selected policy is ineligible")
            spec = deepcopy(selected["policy"])
            require(not spec.get("config_adapter"), "New conditions cannot contain legacy adapters")
            common.verify_policy(spec, role, directory)
            spec["program"] = str(Path(spec["program"]).resolve())
            roles[role] = spec
            selections[role] = selected.get("selection")
            inputs[str(path)] = file_hash(path)
        entries.append(dict(variant=variant, method=variant, seed=seed, run=str(directory), roles=roles,
                            selections=selections, input_sha256=inputs))
    return entries


def load_reference_panel(path, task):
    """Freeze identities only. Historical test metrics never determine peers."""
    path = Path(path).resolve()
    panel = read(path)
    require(isinstance(panel, dict), "Missing reference manifest")
    require(panel.get("schema") == common.SCHEMA and panel.get("version") == VERSION,
            "Expected a frozen paper-code main-method reference panel")
    require(panel.get("manifest_id") == digest({k: v for k, v in panel.items() if k != "manifest_id"}),
            "Reference panel fingerprint changed")
    require(panel.get("task") == task, "Reference panel uses a different physical game")
    pool_seeds=panel.get("evolution_seeds", [])
    require(panel.get("methods") == list(common.METHODS) and len(pool_seeds)==1,
            "Reference panel must contain all eight methods and exactly one declared training seed")
    peer_seed=pool_seeds[0]
    entries = panel["entries"]
    require(len(entries) == 8 and {(e["method"], e["seed"]) for e in entries} ==
            {(method, peer_seed) for method in common.METHODS}, "Reference members are incomplete/duplicated")
    rebuilt = common.build_manifest(entries, task, panel["source_hash"])
    rebuilt["version"] = panel["version"]
    rebuilt["manifest_id"] = digest({k: v for k, v in rebuilt.items() if k != "manifest_id"})
    require(rebuilt == panel, "Reference fixtures/protocol are not the frozen eight-method panel")
    peers = []
    for method in PEER_METHODS:
        entry = next(e for e in entries if e["method"] == method)
        for role in ROLES:
            common.verify_policy(entry["roles"][role], role, entry.get("run"))
            require(not entry.get("evaluation_only_import",False), "Reference policies must be newly trained in the release")
            adapter = entry["roles"][role].get("config_adapter")
            require(adapter is None, "Legacy adapters are excluded from this code-only release")
            if adapter:
                require(entry.get("evaluation_only_import") is True and
                        entry.get("provenance", {}).get("source_task") == "escaping",
                        "Legacy reference lacks escaping provenance")
        peers.append(deepcopy(entry))
    return dict(panel_manifest=str(path), panel_manifest_sha256=file_hash(path),
                panel_manifest_id=panel["manifest_id"], version=panel["version"], source_hash=panel["source_hash"],
                task=deepcopy(task), peer_seed=peer_seed, peers=peers,
                interpretation="The same seven fixed, newly trained reference peers for every condition and training seed; no peer reselection.")


def _chosen_seeds(seeds):
    seeds = tuple(seeds)
    require(seeds and all(type(seed) is int and seed >= 0 for seed in seeds) and len(seeds) == len(set(seeds)),
            "Select distinct nonnegative training seeds")
    return tuple(sorted(seeds))


def build_manifest(entries, task, source, reference, *, seeds=SEEDS):
    seeds = _chosen_seeds(seeds)
    task = common._task_dict(task)
    require(reference["task"] == task and type(reference["peer_seed"]) is int and reference["peer_seed"] >= 0, "Reference environment/seed differs")
    peers = deepcopy(reference["peers"])
    require(len(peers) == 7 and {(p["method"], p["seed"]) for p in peers} ==
            {(method, reference["peer_seed"]) for method in PEER_METHODS}, "Exactly seven distinct peers of the declared reference seed required")
    peers.sort(key=lambda p: PEER_METHODS.index(p["method"]))
    for peer in peers:
        require(set(peer["roles"]) == set(ROLES), "Both reference roles required")
        for role in ROLES:
            require(peer["roles"][role].get("role") == role and "rule" not in peer["roles"][role], "Invalid peer role")
    entries = deepcopy(list(entries))
    expected = {(v, s) for v in VARIANTS for s in seeds}
    require(len(entries) == len(expected) and {(e["variant"], e["seed"]) for e in entries} == expected,
            "All four conditions for exactly the selected training seeds are required once")
    entries.sort(key=lambda e: (e["seed"], VARIANTS.index(e["variant"])))
    for entry in entries:
        entry["id"] = member_id(entry["variant"], entry["seed"])
        require(set(entry["roles"]) == set(ROLES), "Both selected condition roles required")
        for role in ROLES:
            require(entry["roles"][role].get("role") == role and "rule" not in entry["roles"][role], "Invalid selected role")
            require(not entry["roles"][role].get("config_adapter"), "Legacy policies cannot serve as new conditions")
    fixtures = []
    officials = {role: rule_specs(role) for role in ROLES}
    require(all(len(values) == 4 for values in officials.values()), "Exactly four Official opponents per role required")

    def add(entry, phase, role, other_spec, scene, peer=None):
        other = "pursuer" if role == "runner" else "runner"
        value = dict(schema=SCHEMA, phase=phase, evolution_seed=entry["seed"], seed=scene,
                     candidate=entry["id"], candidate_role=role,
                     runner_member=entry["id"] if role == "runner" else None,
                     pursuer_member=entry["id"] if role == "pursuer" else None,
                     peer_method=peer["method"] if peer else None, peer_seed=reference["peer_seed"] if peer else None,
                     source_hash=source, task_hash=digest(task),
                     reference_panel_id=reference["panel_manifest_id"],
                     **{role: deepcopy(entry["roles"][role]), other: deepcopy(other_spec)})
        fixtures.append(dict(value, id=digest(value)))

    for entry in entries:
        for role in ROLES:
            other = "pursuer" if role == "runner" else "runner"
            for opponent in officials[other]:
                for scene in common.OFFICIAL_SEEDS:
                    add(entry, "official", role, opponent, scene)
            for peer in peers:
                for scene in common.CROSSPLAY_SEEDS:
                    add(entry, "crossplay", role, peer["roles"][other], scene, peer)
    game_count = len(VARIANTS) * len(seeds) * 82
    require(len(fixtures) == game_count and len({f["id"] for f in fixtures}) == game_count, "Unexpected/duplicated fixture count")
    payload = dict(schema=SCHEMA, version=VERSION, source_hash=source, task=task,
                   variants=list(VARIANTS), evolution_seeds=list(seeds), entries=entries,
                   reference=deepcopy(reference), officials=officials,
                   official_seeds=list(common.OFFICIAL_SEEDS), crossplay_seeds=list(common.CROSSPLAY_SEEDS),
                   fixtures=fixtures, protocol=dict(official_per_member=40, crossplay_per_member=42,
                   appearances_per_member=82, physical_game_count=game_count,
                   scoring="Terminal wins 1, draws .5, losses 0; current task has no draws",
                   aggregation="Every game scores one focal condition; pooled weights 40/82 Official and 42/82 Cross-play",
                   pairing="Same training seed, opponent identity, role and scene; all conditions use the same declared reference peer seed"))
    return dict(payload, manifest_id=digest(payload))


def verify_manifest(manifest, *, check_files=True, check_source=True):
    require(isinstance(manifest, dict) and manifest.get("schema") == SCHEMA and manifest.get("version") == VERSION,
            "Wrong ablation panel schema/version")
    require(manifest.get("manifest_id") == digest({k: v for k, v in manifest.items() if k != "manifest_id"}),
            "Panel fingerprint changed")
    require(build_manifest(manifest["entries"], manifest["task"], manifest["source_hash"], manifest["reference"],
                           seeds=manifest["evolution_seeds"]) == manifest,
            "Frozen schedule or protocol changed")
    if check_source:
        require(source_hash() == manifest["source_hash"] and asdict(task_config()) == manifest["task"],
                "Evaluation source/runtime/environment changed")
    if check_files:
        reference = manifest["reference"]
        require(file_hash(reference["panel_manifest"]) == reference["panel_manifest_sha256"], "Reference manifest changed")
        for entry in manifest["entries"] + reference["peers"]:
            for role in ROLES:
                common.verify_policy(entry["roles"][role], role, entry.get("run"))
            for path, expected in entry.get("input_sha256", {}).items():
                require(file_hash(path) == expected, "Selection provenance changed")


def freeze(runs_file, reference_panel, output, *, seeds=SEEDS):
    seeds = _chosen_seeds(seeds)
    task, source = asdict(task_config()), source_hash()
    supplied = read(runs_file)
    require(isinstance(supplied, dict) and isinstance(supplied.get("runs"), list), "Expected an explicit runs list")
    entries = load_entries(supplied["runs"], task, source)
    reference = load_reference_panel(reference_panel, task)
    manifest = build_manifest(entries, task, source, reference, seeds=seeds)
    verify_manifest(manifest)
    output = Path(output).resolve()
    for entry in entries + reference["peers"]:
        directory = Path(entry["run"]).resolve()
        require(not output.is_relative_to(directory) and not directory.is_relative_to(output), "Panel must be separate from policy runs")
    existing = read(output / "manifest.json")
    require(existing is None or existing == manifest, "Panel differs; use a new output directory")
    atomic(output / "manifest.json", manifest)
    return manifest


def _mean_std(values):
    return dict(mean=statistics.mean(values), sample_std=statistics.stdev(values) if len(values) > 1 else None,
                n=len(values))


def _paired_key(appearance):
    return appearance["phase"], appearance["role"], appearance["opponent"], appearance["result"]["seed"]


def summarize(manifest, rows):
    seeds = _chosen_seeds(manifest["evolution_seeds"])
    rows = sorted(rows, key=lambda r: r["fixture_id"])
    initial = common.audit_records(manifest, rows)
    appearances = defaultdict(list)
    for row in rows:
        fixture, result = row["fixture"], row["result"]
        role = fixture["candidate_role"]
        other = "pursuer" if role == "runner" else "runner"
        points = common.terminal_points(result, manifest["task"])[role]
        appearances[fixture["candidate"]].append(dict(fixture_id=fixture["id"], role=role, phase=fixture["phase"],
                opponent=fixture["peer_method"] or fixture[other]["name"], points=points, result=result))
    members = []
    for entry in manifest["entries"]:
        own = appearances[entry["id"]]
        require(len(own) == 82, "Incomplete focal appearances")
        values = {phase: common._statistics([a for a in own if a["phase"] == phase]) for phase in PHASES[:2]}
        require(values["official"]["games"] == 40 and values["crossplay"]["games"] == 42, "Wrong phase coverage")
        roles = {role: dict(overall=common._statistics([a for a in own if a["role"] == role]),
                 **{phase: common._statistics([a for a in own if a["role"] == role and a["phase"] == phase])
                    for phase in PHASES[:2]}) for role in ROLES}
        require(all(roles[r]["overall"]["games"] == 41 for r in ROLES), "Wrong role coverage")
        by_opponent = {phase: {name: common._statistics([a for a in own if a["phase"] == phase and a["opponent"] == name])
                        for name in sorted({a["opponent"] for a in own if a["phase"] == phase})} for phase in PHASES[:2]}
        members.append(dict(id=entry["id"], variant=entry["variant"], seed=entry["seed"], run=entry.get("run"),
                            **values, pooled=common._statistics(own), by_role=roles, by_opponent=by_opponent,
                            selection=entry.get("selections"), input_sha256=entry.get("input_sha256")))
    lookup = {(m["variant"], m["seed"]): m for m in members}
    for seed in seeds:
        for phase in PHASES:
            ranked = sorted((m for m in members if m["seed"] == seed), key=lambda m: (-m[phase]["points"], m["variant"]))
            previous, rank = None, 0
            for ordinal, member in enumerate(ranked, 1):
                if member[phase]["points"] != previous:
                    rank = ordinal
                member[phase + "_rank"] = rank
                previous = member[phase]["points"]
    variants = []
    for variant in VARIANTS:
        selected = [lookup[variant, seed] for seed in seeds]
        variants.append(dict(variant=variant, seeds=list(seeds),
            **{phase: _mean_std([m[phase]["points"] for m in selected]) for phase in PHASES},
            by_role={role: {phase: _mean_std([m["by_role"][role][phase]["points"] for m in selected])
                           for phase in ("official", "crossplay", "overall")} for role in ROLES}))
    paired = []
    for variant in VARIANTS[1:]:
        differences = []
        for seed in seeds:
            condition, full = lookup[variant, seed], lookup[VARIANTS[0], seed]
            a = {_paired_key(x): x for x in appearances[condition["id"]]}
            b = {_paired_key(x): x for x in appearances[full["id"]]}
            require(len(a) == len(b) == 82 and set(a) == set(b), "Unmatched condition/full fixtures")
            differences.append(dict(seed=seed, paired_games=82,
                **{phase: condition[phase]["points"] - full[phase]["points"] for phase in PHASES},
                by_role={role: {phase: condition["by_role"][role][phase]["points"] - full["by_role"][role][phase]["points"]
                               for phase in ("official", "crossplay", "overall")} for role in ROLES},
                gained_games=sum(a[key]["points"] > b[key]["points"] for key in a),
                lost_games=sum(a[key]["points"] < b[key]["points"] for key in a)))
        paired.append(dict(variant=variant, reference="qd_full", seed_differences=differences,
            **{phase: _mean_std([d[phase] for d in differences]) for phase in PHASES},
            by_role={role: {phase: _mean_std([d["by_role"][role][phase] for d in differences])
                           for phase in ("official", "crossplay", "overall")} for role in ROLES}))
    seed_panels = []
    for seed in seeds:
        selected = [r for r in rows if r["fixture"]["evolution_seed"] == seed]
        seed_panels.append(dict(seed=seed, physical_games=len(selected), scored_appearances=len(selected),
             physical_games_by_phase=dict(Counter(r["fixture"]["phase"] for r in selected)),
             initial_state_hashes={str(r["fixture"]["seed"]): r["result"]["initial_state_hash"] for r in selected},
             games_by_scene_seed=dict(Counter(str(r["fixture"]["seed"]) for r in selected))))
    return dict(schema=SCHEMA, manifest_id=manifest["manifest_id"], complete=True, physical_games=len(rows),
                evolution_seeds=list(seeds), training_seed_count=len(seeds),
                scored_appearances=len(rows), initial_state_hashes=initial, seed_panels=seed_panels,
                members=members, variants=variants, paired_differences=paired, reference=manifest["reference"],
                primary_metric="pooled_points", statistical_unit=f"training seed; {len(seeds)} paired differences per contrast",
                interpretation="Newly trained four-condition comparison against one explicitly frozen peer pool. No condition-vs-condition matches; no inference over opponent-training-seed variance.")


def write_summary(output, summary):
    output = Path(output)
    atomic(output / "summary.json", summary)
    flat = []
    for member in summary["members"]:
        row = {k: member[k] for k in ("variant", "seed", "run")}
        for phase in PHASES:
            row[phase + "_rank"] = member[phase + "_rank"]
            row.update({phase + "_" + k: member[phase][k] for k in ("points", "games", "wins", "draws", "losses")})
        for role in ROLES:
            for phase in ("official", "crossplay", "overall"):
                row.update({role + "_" + phase + "_" + k: member["by_role"][role][phase][k]
                            for k in ("points", "games", "wins", "draws", "losses")})
        flat.append(row)
    def write_csv(name, records):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
        common._atomic_text(output / name, stream.getvalue())
    write_csv("summary.csv", flat)
    differences = []
    for contrast in summary["paired_differences"]:
        for delta in contrast["seed_differences"]:
            row = dict(variant=contrast["variant"], reference="qd_full", seed=delta["seed"],
                       paired_games=delta["paired_games"], gained_games=delta["gained_games"], lost_games=delta["lost_games"],
                       **{phase + "_delta": delta[phase] for phase in PHASES})
            for role in ROLES:
                row.update({role + "_" + phase + "_delta": delta["by_role"][role][phase]
                            for phase in ("official", "crossplay", "overall")})
            differences.append(row)
    write_csv("paired_differences.csv", differences)
    seed_count = summary["training_seed_count"]
    lines = ["# Unified pursuit–escape: single-factor ablations", "", summary["interpretation"], "",
             f"Complete: {summary['physical_games']} physical games; 82 focal appearances per condition/seed (40 Official + 42 Cross-play), 41 per role.",
             f"Training seeds: {', '.join(map(str, summary['evolution_seeds']))} (n={seed_count}).",
             "Primary metric: Cross-play terminal-win points. Equal game weights; Official/Cross-play weights 40/82 and 42/82. No draws under these rules.",
             "Same points share rank within each seed. Dense scores, speed and distance do not break ties.",
             f"Reference panel: `{summary['reference']['panel_manifest_id']}`; 14 fixed peer policies from the declared reference training seed.",
             f"Initial-state audit: {len(summary['initial_state_hashes'])} scene hashes paired across all conditions, roles and seeds.", "",
             "| Condition | Official mean ± SD | Cross-play mean ± SD | Pooled mean ± SD | Runner pooled | Pursuer pooled |",
             "|---|---:|---:|---:|---:|---:|"]
    display = lambda v: (f"{v['mean']:.2%} ± {v['sample_std']:.2%}" if v["sample_std"] is not None
                         else f"{v['mean']:.2%} (SD unavailable)")
    for variant in summary["variants"]:
        lines.append(f"| {variant['variant']} | {display(variant['official'])} | {display(variant['crossplay'])} | "
                     f"{display(variant['pooled'])} | {display(variant['by_role']['runner']['overall'])} | {display(variant['by_role']['pursuer']['overall'])} |")
    lines += ["", f"Paired differences are ablation − full, matched by training seed: {seed_count} seed differences per contrast. "
              "Sample SD is across training seeds, not individual games; it is unavailable for a single seed.", "",
              "| Contrast | Official Δ ± SD | Cross-play Δ ± SD | Pooled Δ ± SD |",
              "|---|---:|---:|---:|"]
    for contrast in summary["paired_differences"]:
        lines.append(f"| {contrast['variant']} − qd_full | {display(contrast['official'])} | {display(contrast['crossplay'])} | {display(contrast['pooled'])} |")
    lines += ["", "| Seed | Condition | Rank | Official | Cross-play | Pooled | W/D/L |", "|---:|---|---:|---:|---:|---:|---|"]
    for member in summary["members"]:
        p = member["pooled"]
        lines.append(f"| {member['seed']} | {member['variant']} | {member['pooled_rank']} | {member['official']['points']:.2%} | "
                     f"{member['crossplay']['points']:.2%} | {p['points']:.2%} | {p['wins']}/{p['draws']}/{p['losses']} |")
    if seed_count == 1:
        lines += ["", "Single-seed results cannot estimate variation across training seeds or establish statistical significance."]
    lines += ["", f"Only {seed_count} training seed(s) and one fixed peer pool are evaluated. Official uses familiar rule families on held-out scenes. "
              "Games and opponents are paired measurements, not independent training repetitions. Raw role diagnostics remain in cache/; "
              "per-seed scene coverage, selection provenance and peer identities are in summary.json and manifest.json.", ""]
    common._atomic_text(output / "REPORT.md", "\n".join(lines))


OUTPUTS = ("summary.json", "summary.csv", "paired_differences.csv", "REPORT.md", "complete.json")


def _clear_completion(output):
    for name in OUTPUTS:
        (output / name).unlink(missing_ok=True)


def run(output, *, workers=4, batch_size=8, timeout=240):
    require(type(workers) is int and 1 <= workers <= 8, "Use 1..8 bounded workers")
    require(type(batch_size) is int and 1 <= batch_size <= 16, "Use batches of 1..16 games")
    require(0 < timeout <= 1800, "Invalid per-batch timeout")
    output = Path(output).resolve()
    manifest = read(output / "manifest.json")
    verify_manifest(manifest)
    total = len(manifest["fixtures"])
    with (output / "panel.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _clear_completion(output)
        rows = []
        try:
            rows = common.read_cache(manifest, output)
            done = {r["fixture_id"] for r in rows}
            pending = [f for f in manifest["fixtures"] if f["id"] not in done]
            atomic(output / "status.json", dict(status="running", completed=len(rows), total=total))
            parts = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(common._play_part, manifest["task"], part, timeout): part for part in parts}
                try:
                    for future in as_completed(futures):
                        part = futures[future]
                        results, cost = future.result()
                        require(len(results) == len(part), "Incomplete worker batch")
                        additions = [common.make_record(manifest, f, r) for f, r in zip(part, results)]
                        common.audit_records(manifest, rows + additions, complete=False)
                        verify_manifest(manifest)
                        for row in additions:
                            atomic(output / "cache" / (row["fixture_id"] + ".json"), row)
                        rows.extend(additions)
                        ids = [f["id"] for f in part]
                        atomic(output / "batch_costs" / (digest(ids) + ".json"), dict(manifest_id=manifest["manifest_id"], fixture_ids=ids, cost=cost))
                        atomic(output / "status.json", dict(status="running", completed=len(rows), total=total))
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
            verify_manifest(manifest)
            summary = summarize(manifest, rows)
            write_summary(output, summary)
            atomic(output / "complete.json", dict(manifest_id=manifest["manifest_id"], summary_hash=digest(summary)))
            atomic(output / "status.json", dict(status="complete", completed=len(rows), total=total))
            return summary
        except BaseException as error:
            _clear_completion(output)
            atomic(output / "status.json", dict(status="incomplete", completed=len(rows), total=total, error=repr(error)))
            raise


def report(output):
    output = Path(output).resolve()
    with (output / "panel.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _clear_completion(output)
        try:
            manifest = read(output / "manifest.json")
            verify_manifest(manifest)
            summary = summarize(manifest, common.read_cache(manifest, output))
            verify_manifest(manifest)
            write_summary(output, summary)
            atomic(output / "complete.json", dict(manifest_id=manifest["manifest_id"], summary_hash=digest(summary)))
            return summary
        except BaseException:
            _clear_completion(output)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freezing = sub.add_parser("freeze")
    freezing.add_argument("--runs-file", required=True, type=Path)
    freezing.add_argument("--reference-panel", required=True, type=Path)
    freezing.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS),
                          help="Training seeds to evaluate; all four conditions are required for every selected seed")
    running = sub.add_parser("run")
    running.add_argument("--workers", type=int, default=4)
    running.add_argument("--batch-size", type=int, default=8)
    running.add_argument("--timeout", type=float, default=240)
    reporting = sub.add_parser("report")
    for command in (freezing, running, reporting):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze(args.runs_file, args.reference_panel, args.output, seeds=args.seeds)
        print(json.dumps(dict(manifest_id=result["manifest_id"], physical_games=len(result["fixtures"])) ))
    else:
        result = run(args.output, workers=args.workers, batch_size=args.batch_size, timeout=args.timeout) if args.command == "run" else report(args.output)
        print(json.dumps(dict(variants=result["variants"], paired_differences=result["paired_differences"]), indent=2))


if __name__ == "__main__":
    main()
