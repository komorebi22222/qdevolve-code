"""Evidence-grounded, phase-aware prompts shared by the four QD methods."""
import difflib
import hashlib
import json

from skydiscover.context_builder.default import DefaultContextBuilder
from skydiscover.context_builder.utils import prog_attr
from suite.feedback_capture import ARTIFACT, VERSION, finite, game_key

DEFAULTS = dict(enabled=True, version=VERSION, memory_entries=24, memory_in_prompt=4,
                reference_code_chars=20000, feedback_chars=16000,
                stagnation_window=8, audit_prompts=True)

DESCRIPTORS = {
    "team_forward_depth": "Mean active-agent progress from own flag toward enemy flag (0..1).",
    "attack_commitment": "Fraction of agent-time on the enemy side (0..1).",
    "two_agent_attack_depth": "Second-most-forward active agent's progress (0..1).",
    "defensive_anchor_depth": "One minus the least-forward active agent's progress (0..1).",
    "territorial_split_rate": "Fraction of steps with active teammates on both halves (0..1).",
    "longitudinal_role_separation": "Forward progress gap between most/least advanced active agents (0..1).",
    "role_specialization": "Normalized dispersion of per-agent average forward progress (0..1).",
    "anchor_role_rotation": "Normalized entropy of the least-forward active agent's identity (0..1); not a switch count.",
    "coordinated_attack_rate": "Fraction of steps with at least two active agents in enemy half (0..1).",
    "defensive_anchor_rate": "Fraction of steps with an active agent in the defensive third (0..1).",
    "formation_spread": "Normalized mean pairwise teammate spacing (0..1).",
}


def code_hash(program):
    return hashlib.sha256(prog_attr(program, "solution", "").encode()).hexdigest()


def measurement(program):
    value = (prog_attr(program, "artifacts", {}) or {}).get(ARTIFACT, {})
    return value if isinstance(value, dict) else {}


def signature(program):
    return measurement(program).get("evaluation_signature")


def quality(metrics, objectives):
    values = [metrics.get(name) for name in objectives]
    return tuple(values) if all(finite(v) for v in values) else None


def comparison(child, parent, objectives):
    left, right = quality(child, objectives), quality(parent, objectives)
    if left is None or right is None:
        return "unavailable (missing quality metrics)"
    for name, new, old in zip(objectives, left, right):
        if new != old:
            return f"{'improved' if new > old else 'regressed'} at {name}: {old:.7g} -> {new:.7g}"
    return "equal quality tuple (archive timestamp tie-break not treated as improvement)"


def paired_deltas(parent, child):
    if not signature(parent) or signature(parent) != signature(child):
        return []
    old = {game_key(g): g for g in measurement(parent).get("games", [])}
    new = {game_key(g): g for g in measurement(child).get("games", [])}
    if old.keys() != new.keys():
        return []
    return [dict(opponent=new[k]["opponent"], seed=new[k]["seed"],
                 score_win_change=int(new[k]["score_win"]) - int(old[k]["score_win"]),
                 capture_margin_change=new[k]["competition_capture_margin"] - old[k]["competition_capture_margin"],
                 grab_margin_change=new[k]["competition_grab_margin"] - old[k]["competition_grab_margin"])
            for k in sorted(old)]


def clip(text, limit):
    text = str(text)
    return text if len(text) <= limit else text[:max(0, limit - 30)] + "\n[excerpt truncated]"


def number(value):
    return f"{value:.7g}" if finite(value) else "unavailable"


def json_text(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":"))


def phase_from_label(label, frozen):
    if "adaptive_hqd_pilot_style=" in label or not frozen:
        return "pilot"
    if "hqd_phase=exploration" in label:
        return "exploration"
    if "hqd_phase=refinement" in label:
        return "refinement"
    return "qd_search"


def summarize_metrics(program, objectives, descriptors):
    metrics = prog_attr(program, "metrics", {}) or {}
    result = {name: metrics[name] if finite(metrics.get(name)) else None for name in objectives}
    result["combined_score_diagnostic_only"] = metrics.get("combined_score")
    result["descriptors"] = {name: dict(mean=metrics.get(name), across_opponent_std=metrics.get(name + "_std"))
                              for name in descriptors if finite(metrics.get(name))}
    return result


def memory_entry(parent, child, *, iteration, phase, error, objectives,
                 best_before, best_after, coverage_before, coverage_after):
    same = bool(parent and child and signature(parent) and signature(parent) == signature(child))
    parent_metrics = prog_attr(parent, "metrics", {}) or {}
    child_metrics = prog_attr(child, "metrics", {}) or {}
    old_quality, new_quality = quality(best_before or {}, objectives), quality(best_after or {}, objectives)
    old_code, new_code = prog_attr(parent, "solution", ""), prog_attr(child, "solution", "")
    diff = "\n".join(difflib.unified_diff(old_code.splitlines(), new_code.splitlines(), n=2)) if new_code else ""
    return dict(iteration=iteration, phase=phase, signature=signature(parent),
                parent_hash=code_hash(parent), child_hash=code_hash(child) if child else None,
                parent_cell=(prog_attr(parent, "metadata", {}) or {}).get("behavior_descriptor_coords"),
                outcome=("invalid candidate" if error else comparison(child_metrics, parent_metrics, objectives)
                         if same else "not comparable: missing or changed evaluation conditions"),
                error=clip(error, 800) if error else None, changes=clip(diff, 1600),
                paired_deltas=paired_deltas(parent, child) if same and not error else [],
                archive_improved=(new_quality > old_quality) if same and old_quality and new_quality else None,
                coverage_gained=coverage_after > coverage_before if same else None)


class QDFeedbackBuilder(DefaultContextBuilder):
    """Replace the generic scalar-score template, keeping native parent/style labels."""
    def __init__(self, config):
        super().__init__(config)
        self.settings = config.benchmark_config["qd_feedback"]
        self.last_audit = {}

    def build_prompt(self, current_program, context=None, **kwargs):
        context = context or {}
        details = context.get("qd_feedback_context", {})
        if isinstance(current_program, dict):
            label, parent = next(iter(current_program.items()))
        else:
            label, parent = "", current_program
        objectives = list(self.config.search.database.quality_objectives)
        names = details.get("descriptor_names", list(self.config.search.database.behavior_descriptor_names))
        phase = phase_from_label(label, details.get("partition_frozen", True))
        evidence = measurement(parent)
        sections = ["# Decision Contract\nQuality order (maximize lexicographically, never sum):\n" +
                    " -> ".join(objectives) +
                    "\ncombined_score is diagnostic, not the archive selection objective. "
                    "official_opponent_wins uses combined_score > 0, including dense tie-breaks; "
                    "in Coevolve the name also includes historical opponents. Capture draws are reported separately.",
                    "# Current Search Stage\n" + phase + "\n" + label,
                    "# Parent Measurements\n" + json_text(summarize_metrics(parent, objectives, names))]
        ablation = self.config.benchmark_config.get("mctf_ablation", {})
        if ablation.get("success_only"):
            from suite.ablation import SUCCESS_INSTRUCTION
            sections[0] += "\n" + SUCCESS_INSTRUCTION
        sections.append(self._stage_guidance(phase))
        geometry = {key: details.get(key) for key in ("descriptor_names", "bin_edges", "partition_frozen",
                                                     "occupied_niches", "total_niches")}
        sections.append("# Behavior Grid\n" + json_text(geometry) + "\n" +
                        "\n".join(f"{name}: {DESCRIPTORS.get(name, 'Use the measured evaluator definition.')}" for name in names) +
                        "\nDescriptor standard deviations are variation ACROSS OPPONENTS, not repeated-run uncertainty. "
                        "Do not claim a grid-boundary crossing proves tactical robustness.")
        if context.get("errors"):
            sections.append(self._repairs(context["errors"]))
        sections.append(self._matchups(evidence))
        selected_memory = self._memory(parent, details.get("memory", []))
        sections.append("# Recent Measured Edits\n" + ("\n".join(json_text(e) for e in selected_memory)
                        if selected_memory else "No comparable recorded edits for this opponent roster yet."))
        recent = [e for e in details.get("memory", [])
                  if e.get("signature") == signature(parent) and e.get("phase") == phase]
        window = self.settings["stagnation_window"]
        if phase != "pilot" and len(recent) >= window and all(e.get("archive_improved") is False and e.get("coverage_gained") is False
                                         for e in recent[-window:]):
            sections.append(f"# Plateau Observation\nNo archive-quality or coverage gain in the last {window} recorded "
                            "slots on this roster. This is not proof of a global optimum. "
                            "Test one different tactical mechanism suggested by the weakest matchup, "
                            "instead of repeating an ineffective constant change; keep the requested style.")
        support = "\n\n".join(sections)
        support = clip(support, self.settings["feedback_chars"])
        references, reference_audit = self._references(
            parent, context.get("other_context_programs", {}), objectives, names)
        solution = prog_attr(parent, "solution", "")
        user = support + "\n\n" + references + "\n\n# Current Solution (only this code is editable)\n```python\n" + solution + "\n```\n\n" + self._output_contract()
        system = self._get_system_message()
        self.last_audit = dict(version=VERSION, phase=phase, parent_id=prog_attr(parent, "id"),
                               parent_hash=code_hash(parent), evaluation_signature=signature(parent),
                               memory_iterations=[e["iteration"] for e in selected_memory],
                               references=reference_audit, support_chars=len(support),
                               user_chars=len(user), system_chars=len(system), parent_code_complete=True)
        return {"system": system, "user": user}

    @staticmethod
    def _stage_guidance(phase):
        if phase == "pilot":
            return ("# Edit Scope\nPilot: follow the requested structural style. Diversity is primary; "
                    "do not collapse into the best-scoring reference. Change roles, coordination, or timing "
                    "coherently while retaining a runnable competitive policy. Quality observations are guardrails, "
                    "not a command to abandon the requested style. The descriptor pair and grid are not frozen: "
                    "candidate measurements describe behavior; provisional grid coverage is not the pilot target.")
        if phase == "exploration":
            return ("# Edit Scope\nExplore the explicitly requested niche through a meaningful structural change. "
                    "Use the supplied numeric bounds, not score/complexity as behavior axes. "
                    "Keep working action handling and basic attack/return/defense capabilities.")
        return ("# Edit Scope\nImprove the first limiting quality criterion while protecting already successful matchups. "
                "Prefer one coherent, testable tactical change; preserve unrelated working branches. "
                "During refinement retain the requested niche/style. Do not alter many thresholds at once or "
                "copy the global best's entire architecture. If local edits have repeatedly failed, test one "
                "alternative mechanism rather than repeating the same edit.")

    @staticmethod
    def _matchups(data):
        if not data.get("games"):
            return "# Matchup Evidence\nUnavailable. Do not invent per-opponent outcomes, events, or failure causes."
        lines = ["# Matchup Evidence (training only)",
                 "opponent | seed | score win | capture result | captures own:opp | grabs own:opp | tags own:opp | collisions own:opp | OOB own:opp"]
        games = sorted(data["games"], key=lambda g: (g["score_win"], g["competition_capture_margin"], g["opponent"]))
        for g in games:
            lines.append(f"{g['opponent']} | {g['seed']} | {g['score_win']} | {g['capture_outcome']} | " +
                         " | ".join(f"{number(g['own_' + k])}:{number(g['opponent_' + k])}"
                                    for k in ("captures", "grabs", "tags", "collisions", "auto_tags")))
            process = g.get("process", {})
            if process.get("available"):
                lines.append("Observed process: " + json_text({"opponent": g["opponent"], **process}))
            else:
                lines.append("Process trace unavailable; aggregate outcomes remain valid.")
            if g["own_grabs"] == 0:
                lines.append("Observation: no successful pickup. Route access/engagement timing are hypotheses to inspect, not established causes.")
            elif g["own_captures"] < g["own_grabs"]:
                lines.append("Observation: fewer captures than pickups. Inspect return handling; censored possession is not a confirmed failed return.")
        lines.append("Protect successful matchups: " + ", ".join(g["opponent"] for g in games if g["score_win"]))
        lines.append("These are fixed-start training games, not a robustness estimate or held-out test. "
                     "Event times are simulated seconds. Compare only identical opponent/seed/role signatures; "
                     "never compare scores across Coevolve roster changes.")
        return "\n".join(lines)

    def _memory(self, parent, entries):
        sig = signature(parent)
        if not sig:
            return []
        same = [e for e in entries if e.get("signature") == sig]
        sha = code_hash(parent)
        direct = [e for e in same if sha in (e.get("parent_hash"), e.get("child_hash"))]
        other = [e for e in same if e not in direct]
        chosen = (list(reversed(direct)) + list(reversed(other)))[:self.settings["memory_in_prompt"]]
        return [dict(e, relation="same code lineage" if e in direct else "other lineage; contextual evidence only") for e in chosen]

    @staticmethod
    def _repairs(attempts):
        lines = ["# Retry Repair\nRepair the listed execution/diff error before further tactical changes. "
                 "Every SEARCH block must match the unchanged Current Solution, not a failed retry."]
        for attempt in attempts[-2:]:
            meta = attempt.get("metadata", {})
            lines.append("Error: " + clip(meta.get("error", "unknown"), 800))
            excerpt = attempt.get("llm_response") or attempt.get("solution") or ""
            lines.append("Failed excerpt (not the editable parent):\n" + clip(excerpt, 1600))
        return "\n".join(lines)

    def _references(self, parent, contexts, objectives, names):
        if not isinstance(contexts, dict):
            contexts = {"Sampled references": contexts}
        seen = {code_hash(parent)}
        remaining = self.settings["reference_code_chars"]
        lines, audit = ["# Sampled References (read-only)"], []
        for label, programs in contexts.items():
            for program in programs:
                sha = code_hash(program)
                if sha in seen:
                    audit.append(dict(id=prog_attr(program, "id"), included=False, reason="duplicate code"))
                    continue
                seen.add(sha)
                same = bool(signature(parent) and signature(parent) == signature(program))
                outcome = comparison(prog_attr(program, "metrics", {}), prog_attr(parent, "metrics", {}), objectives) if same else "not comparable (missing or different evaluation signature)"
                lines.append(f"Reference {prog_attr(program, 'id')} / {clip(label, 120)}: {outcome}")
                lines.append(json_text(summarize_metrics(program, objectives, names)))
                solution = prog_attr(program, "solution", "")
                included = len(solution) <= remaining
                if included:
                    lines.append("```python\n" + solution + "\n```")
                    remaining -= len(solution)
                else:
                    lines.append("[Reference code omitted to preserve the context budget; metrics only.]")
                audit.append(dict(id=prog_attr(program, "id"), included=included,
                                  reason="full code" if included else "reference code budget"))
        return "\n".join(lines), audit

    def _output_contract(self):
        instructions = ("# Output Contract\nGive at most three short lines naming the observed issue, your single edit hypothesis, "
                        "and the matchup/descriptor expected to change. This is a hypothesis, not a claim of tested improvement. "
                        "Preserve class solution and compute_action, valid finite actions, and the task's action semantics. "
                        "Avoid new dependencies, random behavior, or edits to the evaluator/opponents.\n")
        if self.config.diff_based_generation:
            return instructions + (
                "Then emit only exact SEARCH/REPLACE blocks against Current Solution. Preserve whitespace exactly; "
                "never use a reference or failed attempt as the SEARCH source.\n"
                "<<<<<<< SEARCH\n<verbatim original code>\n=======\n<replacement code>\n>>>>>>> REPLACE\n")
        return instructions + "Then emit the complete replacement program in one ```python code block, without ellipses.\n"
