"""Cooperative QD v13: semantic structure checks for geometry proposals."""
import ast
import json
from pathlib import Path

from coopbench.configuration import OBJECTIVES, STYLES, configuration
from coopbench.controllers import BudgetAdaptive, CoopAdaptiveDatabase
from coopbench.storage import append, digest

PROFILE = "coop_qd_v13"
QUALITY_FORMULAS = {
    "aggregation": "q=1/(1+d_maxmin+sqrt(Var_spat)+connected_components-1)",
    "flocking": "q=1/(1+mean_beacon_distance+sqrt(Var_spat)+mean_velocity_error)",
    "pursuing": "q=1/(1+mean_beacon_distance+sqrt(Var_spat)+mean_velocity_error)",
    "shaping": "q=1/(1+4*d_proc+center_error)",
    "bridging": "q=1/(1+4*anchored_error+bridge_endpoint_error)",
    "encircling": "q=1/(1+4*d_error+mean_absolute_angular_gap_error)",
    "crossing": "q=0.5*rho_reach+0.5/(1+mean_goal_distance)",
    "coverage": "q=rho_area/(1+Var_NND)",
    "exploration": "q=rho_visit",
    "clustering": "q=0.5*r_achieve+0.5/(1+cluster_center_error)",
}

STRUCTURES = {
    "aggregation": ["Assigned compact formation with collision-free approach and damping",
                    "Local attraction and short-range separation with a common moving center",
                    "Staged convergence with agent-ID ordering, then a compact stationary team"],
    "flocking": ["Compact translating formation controlled in beacon-relative coordinates",
                 "Leader-following with velocity consensus and a compact trailing formation",
                 "Reactive cohesion and alignment with adaptive short-range separation"],
    "shaping": ["Labeled target feedback with damped final settling",
                "Collision-avoiding intermediate waypoints before labeled target convergence",
                "Staggered approach of different agent groups followed by exact settling"],
    "encircling": ["Assigned evenly spaced angles with radial and tangential feedback",
                   "Distributed angular gap equalization with radial error correction",
                   "Staged expansion then angular reorganization and stable settling"],
    "crossing": ["Queue-based right-of-way: wait clear of the barrier, transit the opening, then disperse",
                 "Opposing traffic uses separated lanes inside the opening with entry coordination",
                 "Groupwise alternating passage with collision prediction and explicit yielding"],
    "coverage": ["Distributed spatial responsibility with a spread-out target formation",
                 "Iterative repulsion plus boundary-aware spacing, then damped settling",
                 "Grid-center assignment to coverage regions with deterministic reassignment"],
    "exploration": ["Partitioned parallel sweep routes with explicit finite-state waypoint progress",
                    "Tiled area responsibility with deterministic completion tracking",
                    "Coordinated serpentine routes with assigned lanes and end-of-route settling"],
    "pursuing": ["Compact following formation with beacon-relative position and velocity feedback",
                 "A small leader group with local follower cohesion and short-range separation",
                 "Adaptive compact formation with coordinated turning and relative-velocity damping"],
    "bridging": ["Labeled anchored target feedback with smooth damping",
                 "Staggered movement to the public anchored line with explicit yielding",
                 "Two-stage waypoint approach followed by endpoint and gap correction"],
    "clustering": ["Separate class-center formations with damped collision avoidance",
                   "Class-wise consensus with center attraction and short-range repulsion",
                   "Staged approach by class and agent ID, then compact center formations"],
}
VARIATIONS = ["Use a simple complete implementation and preserve safe action bounds.",
              "Reuse useful measured mechanisms; improve braking and collision clearance.",
              "Address the weakest training scene; keep completion transitions robust."]
METRICS = ["success_count", "worst_quality", "mean_quality", "collision_rate"]
TASK_HINTS = {
    "shaping": "Agent identities are fixed: agent i must use shape_targets[i]. Never permute or dynamically reassign targets.",
    "bridging": "Agent identities and endpoints are fixed: agent i must use bridge_targets[i]. Never rotate, translate, or permute the bridge.",
    "encircling": "Use deterministic agent-ID angular slots to close the maximum angular gap while controlling radius exactly.",
    "coverage": "Coverage is instantaneous, not accumulated, and shape_targets are unrelated. Use a fixed identity-assigned formation rather than chasing currently uncovered cells. One analytic 3-4-3 family derived only from the public arena and coverage radius is rows y=(-1.65,0,1.65), with x=(-1.4,0,1.4) on the outer rows and x=(-2.1,-0.7,0.7,2.1) on the middle row. Start from this geometry, keep every target inside the walls, and use damped PD settling; change it only when measured training evidence justifies the change.",
    "exploration": "Exploration is accumulated. Use persistent within-episode route progress and guard completion of every route.",
    "crossing": (
        "A high rho_reach alone is insufficient: every agent must traverse the opening and the "
        "entire episode must remain contact-free. For a clean structural proposal, implement this "
        "public-geometry schedule literally rather than simplifying it to one waypoint. At step 0, "
        "stable-argsort the initial y coordinates separately for IDs 0:5 and 5:10 and persist each "
        "agent's queue rank r in 0..4. Let side=-1 for IDs 0:5, side=+1 for IDs 5:10, and lane=-0.23 "
        "for IDs 0:5, lane=+0.23 for IDs 5:10. For t<45 use target "
        "(side*(0.78+0.29*r), lane+(r-2)*0.18). For 45<=t<90 use "
        "(side*(0.65+0.28*r), lane). For 90<=t<165 translate both ordered queues to "
        "(-side*(1.77-0.28*r), lane). For 165<=t<220 retain that staggered x while moving to "
        "the agent's fixed crossing_targets y. Only at t>=220 use the complete fixed target. Use "
        "damped PD and non-oscillatory short-range separation. Do not replace this five-stage "
        "schedule with per-agent travel through (0,target_y) or with opposing traffic in one lane. "
        "Use scalar control flow, never boolean-index an array with a scalar stage condition. The "
        "fresh policy module may persist the initial ordering for one episode. Initialize the inverse "
        "rank exactly as below; argsort returns an order, so assigning that order directly as rank is "
        "wrong:\n"
        "_queue_rank = None  # module scope\n"
        "# inside compute_velocities: global _queue_rank\n"
        "if _queue_rank is None:\n"
        "    _queue_rank = np.empty(10, dtype=int)\n"
        "    for start in (0, 5):\n"
        "        order = np.argsort(position[start:start + 5, 1], kind=\"stable\")\n"
        "        _queue_rank[start + order] = np.arange(5)\n"
        "rank = _queue_rank\n"
        "Then construct targets with this scalar stage schedule:\n"
        "if step_idx < 45:\n"
        "    x = side * (0.78 + 0.29 * rank); y = lane + (rank - 2) * 0.18\n"
        "elif step_idx < 90:\n"
        "    x = side * (0.65 + 0.28 * rank); y = lane\n"
        "elif step_idx < 165:\n"
        "    x = -side * (1.77 - 0.28 * rank); y = lane\n"
        "elif step_idx < 220:\n"
        "    x = -side * (1.77 - 0.28 * rank); y = crossing_targets[:, 1]\n"
        "else:\n"
        "    x = crossing_targets[:, 0]; y = crossing_targets[:, 1]\n"
        "target = np.column_stack((x, y)). Keep the controller minimal: action = "
        "2.4*(target-position) - 3.0*velocity plus pairwise separation only inside 0.32 m, "
        "then norm-clip. Do not add lidar, wall, alignment, normalized-goal, or lane-offset terms."
    ),
}


def configure(*args, **kwargs):
    raw = configuration(*args, **kwargs)
    if raw["coopbench"]["method"] != "adaptive_hqd":
        raise ValueError("The optimized profile applies only to AdaptiveHQD")
    task = kwargs["task"]
    db = raw["search"]["database"]
    # Preserve the original pilot that found viable policies reliably. Switch
    # to compact quality refinement only after at least one successful scene.
    db["adaptive_pilot_style_prompts"] = list(STYLES)
    db["quality_objectives"] = OBJECTIVES + ["mean_quality", "worst_quality"]
    db["coop_task"] = task
    raw["search"]["num_context_programs"] = 5
    raw["coopbench"]["optimization"] = PROFILE
    return raw


def metrics(program):
    return {k: program.metrics.get(k) for k in METRICS}


def compact_code(source):
    """Strip prose-only docstrings from reference presentation, never executed code."""
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.body and isinstance(node.body[0], ast.Expr):
                    value = node.body[0].value
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        node.body.pop(0)
                        if not node.body:
                            node.body.append(ast.Pass())
        return ast.unparse(tree)
    except SyntaxError:
        return source


def crossing_structure_missing(source):
    """Return missing semantic parts of the public crossing schedule.

    AST checks ignore comments and formatting while accepting equivalent NumPy
    expressions. They deliberately check structure, not benchmark performance.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ["valid Python syntax"]

    def call_name(call):
        function = call.func
        if isinstance(function, ast.Name):
            return function.id
        if isinstance(function, ast.Attribute):
            return function.attr
        return ""

    def number(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = number(node.operand)
            return None if value is None else -value
        return None

    nodes = list(ast.walk(tree))
    constants = {round(abs(value), 8) for node in nodes
                 if (value := number(node)) is not None}
    names = {node.id for node in nodes if isinstance(node, ast.Name)}
    stable_argsort = any(
        isinstance(node, ast.Call) and call_name(node) == "argsort" and
        any(keyword.arg == "kind" and isinstance(keyword.value, ast.Constant) and
            str(keyword.value.value).lower() == "stable" for keyword in node.keywords)
        for node in nodes
    )
    inverse_rank = False
    for node in nodes:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        if not isinstance(value, ast.Call) or call_name(value) != "arange":
            continue
        if not any(number(argument) == 5 for argument in value.args):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if not isinstance(target, ast.Subscript):
                continue
            owner = ast.unparse(target.value).lower()
            index = ast.unparse(target.slice).lower()
            if "rank" in owner and "order" in index:
                inverse_rank = True

    thresholds = set()
    for node in nodes:
        if not isinstance(node, ast.Compare):
            continue
        if not any(isinstance(item, ast.Name) and item.id == "step_idx" for item in ast.walk(node)):
            continue
        for item in (node.left, *node.comparators):
            value = number(item)
            if value is not None:
                thresholds.add(int(value))

    missing = []
    if not stable_argsort:
        missing.append("stable per-side argsort")
    if not inverse_rank:
        missing.append("inverse rank assignment rank[start + order] = arange(5)")
    if not {45, 90, 165, 220}.issubset(thresholds):
        missing.append("four scalar step_idx phase boundaries")
    geometry = {0.23, 0.28, 0.29, 0.18, 0.78, 0.65, 1.77}
    if not all(round(value, 8) in constants for value in geometry):
        missing.append("two-lane staggered queue geometry")
    if "crossing_targets" not in names:
        missing.append("fixed final crossing targets")
    if round(0.32, 8) not in constants:
        missing.append("0.32 m short-range separation")
    if not ({"target", "position", "velocity"}.issubset(names) and
            {round(2.4, 8), round(3.0, 8)}.issubset(constants)):
        missing.append("minimal 2.4/3.0 damped PD controller")
    return missing


class CooperativeQDDatabase(CoopAdaptiveDatabase):
    def _adaptive_pilot_parent(self):
        return super()._adaptive_pilot_parent()

    def _adaptive_pilot_context(self, parent, limit):
        return super()._adaptive_pilot_context(parent, limit)

    def has_feasible_policy(self):
        return any(float(p.metrics.get("success_count", 0)) > 0 for p in self.programs.values())

    @staticmethod
    def _unique_context(programs, parent, limit):
        seen, result = {digest(parent.solution)}, []
        for p in programs:
            if p is None or digest(p.solution) in seen:
                continue
            seen.add(digest(p.solution))
            result.append(p)
            if len(result) >= limit:
                break
        return result if limit > 0 else []

    def stagnation(self):
        unique = {}
        for p in self.programs.values():
            h = digest(p.solution)
            if h not in unique or p.iteration_found < unique[h].iteration_found:
                unique[h] = p
        best, last_gain = None, 0
        for p in sorted(unique.values(), key=lambda p: (p.iteration_found, p.timestamp)):
            key = self._quality_key(p)[:-1]
            if best is None or key > best:
                best, last_gain = key, p.iteration_found
        return max(0, self.last_iteration - last_gain)

    def sample(self, num_context_programs=2, **kwargs):
        if not self.behavior_descriptor_partition_frozen:
            parent, context = super().sample(num_context_programs, **kwargs)
            _label, p = next(iter(parent.items()))
            self.coop_sample = dict(operator="structural_pilot", parent=p.id, stagnation=0)
            return parent, context

        if not self.has_feasible_policy():
            elites = self._global_elites_by_niche()
            ranked = sorted(elites.values(), key=self._quality_key, reverse=True)
            if not ranked:
                raise RuntimeError("No archive elites for feasibility search")
            formal = max(1, self._formal_iteration() - self.hqd_exploration_max_iterations)
            # Three exploitation steps followed by one clean structural restart.
            geometry_solved = any(float(p.metrics.get("raw_success_rate", 0)) >= .999 for p in ranked)
            task = getattr(self.config, "coop_task", "")
            # Crossing can solve reachability while remaining globally unsafe.
            # Periodic full rewrites let a two-lane schedule replace that geometry.
            restart = formal % 4 == 0 and (not geometry_solved or task == "crossing")
            initial = self.programs.get(self.initial_program_id or "")
            parent = initial if restart and initial is not None else ranked[0]
            island = self.current_island
            self.current_island = (island + 1) % self.num_islands
            niche = self._program_niche(parent)
            alternatives = [p for p in ranked if p.id != parent.id]
            references = [ranked[0]]
            if alternatives:
                references.append(max(alternatives, key=lambda p: (
                    self._niche_distance(self._program_coords(p), self._program_coords(parent)),
                    self._quality_key(p))))
            references += alternatives
            context = [] if restart else self._unique_context(
                references, parent, num_context_programs or 0)
            directive = (
                "This is a clean structural restart. Ignore inherited mechanics and design "
                "directly from the public task metric; do not use targets belonging to another task."
                if restart else
                "Make one structural change that advances the weakest measured scene toward "
                "the exact public success constraints. Preserve useful progress and safety."
            )
            label = (
                f"multiagent_qd_target_island:{island} | hqd_phase=refinement | "
                f"hqd_target_niche={niche}\n\n"
                "## IMPORTANT: FEASIBILITY-FIRST ARCHIVE SEARCH\n"
                "The diversity pilot is complete but no training scene succeeds yet. "
                f"{directive} Do not optimize behavior-cell occupancy until feasibility is reached."
            )
            self.hqd_target_attempts["refinement"][niche] += 1
            self.coop_sample = dict(operator="feasibility", parent=parent.id,
                                    target_niche=niche, target_island=island,
                                    beam="restart" if restart else "leader",
                                    geometry_solved=geometry_solved,
                                    stagnation=self.stagnation())
            return {label: parent}, {"Complementary pilot elites": context}

        self._ensure_phase()
        elites = self._global_elites_by_niche()
        ranked = sorted(elites, key=lambda n: (self._quality_key(elites[n]), n), reverse=True)
        if not ranked:
            raise RuntimeError("No niche elites for cooperative refinement")
        formal = self._formal_iteration() - self.hqd_exploration_max_iterations
        slot = (formal - 1) % 5
        stagnant = self.stagnation()
        operator = "refine" if slot in (0, 1, 3) else "recombine" if slot == 2 else "diverse"
        if stagnant >= 4 and slot == 1:
            operator = "recombine"
        if operator == "refine":
            niche = ranked[0]
        elif operator == "recombine":
            pool = ranked[1:3] or ranked[:1]
            niche = min(pool, key=lambda n: (self.hqd_target_attempts["refinement"][n], ranked.index(n)))
        else:
            # Reconsider all current cells, including those first occupied after pilot.
            niche = min(ranked, key=lambda n: (self.hqd_target_attempts["refinement"][n], ranked.index(n)))
        parent = elites[niche]
        island = self.current_island
        self.current_island = (island + 1) % self.num_islands
        self.hqd_target_attempts["refinement"][niche] += 1
        references = [elites[ranked[0]]]
        alternatives = [elites[n] for n in ranked if elites[n].id != parent.id]
        if alternatives:
            references.append(max(alternatives, key=lambda p: (
                self._niche_distance(self._program_coords(p), self._program_coords(parent)), self._quality_key(p))))
        references += alternatives
        context = self._unique_context(references, parent, num_context_programs or 0)
        directives = {
            "refine": "Make one focused, testable improvement to this strong parent: repair the weakest scene first; after all scenes succeed, improve continuous quality without losing success. Preserve its working architecture.",
            "recombine": "Transfer ONE concrete mechanism from a stronger or complementary archive reference to address a measured parent weakness. Keep the parent interface and successful behavior; avoid a wholesale unrelated rewrite.",
            "diverse": "Improve this less-refined archived style. Use a different coordination or approach mechanism if stalled, while retaining its useful task behavior.",
        }
        label = (f"multiagent_qd_target_island:{island} | hqd_phase=refinement | hqd_target_niche={niche}\n"
                 f"## IMPORTANT: COOPERATIVE {operator.upper()}\n{directives[operator]}\n"
                 f"Parent behavior cell (a guide, not a hard constraint):\n{self._niche_prompt(niche)}\n"
                 "Accept movement to another cell when it improves task quality; old cell elites remain protected.")
        self.coop_sample = dict(operator=operator, parent=parent.id, target_niche=niche,
                                target_island=island, stagnation=stagnant)
        return {label: parent}, {"Complementary archive references": context}


class CooperativeQDController(BudgetAdaptive):
    def _local_edit_mode(self):
        """Protect working task structure while retaining full-rewrite exploration."""
        sample = getattr(self.database, "coop_sample", {})
        operator = sample.get("operator")
        return (operator in {"refine", "recombine"} or
                (operator == "feasibility" and sample.get("geometry_solved", False)
                 and sample.get("beam") != "restart"))

    def _base_prompt(self, current_program, context_programs, failed_attempts):
        previous = self.config.diff_based_generation
        self.config.diff_based_generation = self._local_edit_mode()
        try:
            return super()._build_prompt(current_program, context_programs, failed_attempts)
        finally:
            self.config.diff_based_generation = previous

    def _parse_llm_response(self, llm_response, parent_solution, iteration, attempt, retry_times):
        previous = self.config.diff_based_generation
        self.config.diff_based_generation = self._local_edit_mode()
        try:
            parsed = super()._parse_llm_response(
                llm_response, parent_solution, iteration, attempt, retry_times)
        finally:
            self.config.diff_based_generation = previous
        child, changes, error = parsed
        sample = getattr(self.database, "coop_sample", {})
        task = self.config.benchmark_config["coopbench"]["settings"]["task"]
        if (error is None and child and task == "crossing" and
                sample.get("operator") == "feasibility" and sample.get("beam") == "restart"):
            missing = crossing_structure_missing(child)
            if missing:
                error = ("STRUCTURE_GATE: clean crossing restart omitted required parts of the "
                         f"validated five-stage public-geometry schedule: {missing}. Implement the "
                         "stated stable ranks, two lanes, all phase boundaries, and final targets.")
        return child, changes, error

    def _build_prompt(self, current_program, context_programs, failed_attempts):
        operator = getattr(self.database, "coop_sample", {}).get("operator")
        if operator == "structural_pilot":
            return super()._build_prompt(current_program, context_programs, failed_attempts)
        if operator == "feasibility":
            prompt = self._base_prompt(current_program, context_programs, failed_attempts)
            task = self.config.benchmark_config["coopbench"]["settings"]["task"]
            _label, parent = next(iter(current_program.items()))
            stage = ""
            if task == "crossing" and float(parent.metrics.get("raw_success_rate", 0)) >= .999:
                stage = ("The parent already reaches every assigned target in every training scene. "
                         "Freeze that geometry and now optimize the actual blocker: zero contacts over "
                         "the ENTIRE episode and no illegal crossing. Change traffic scheduling, waiting, "
                         "clearance, and braking; do not trade away rho_reach=1. Return exactly ONE "
                         "SEARCH/REPLACE block that changes one local mechanism.")
            prompt["system"] += f"""
\nFEASIBILITY-FIRST ARCHIVE SEARCH:
Continuous progress is measured by {QUALITY_FORMULAS[task]}.
Success count dominates every dense metric. Use the per-scene evidence to identify the
unmet public constraint, then make one structural repair rather than tuning many constants.
{TASK_HINTS.get(task, '')}
{stage}
Guard empty selections, zero norms, completed routes, and every phase transition.
"""
            return prompt
        label, parent = next(iter(current_program.items()))
        parts = [label, "Parent training metrics: " + json.dumps(metrics(parent), sort_keys=True),
                 "Parent program:\n```python\n" + parent.solution + "\n```",
                 "Parent training evidence:\n" + parent.artifacts.get("task_feedback", "Unavailable")]
        old_metrics = parent.metadata.get("parent_metrics", {})
        delta = {k: round(parent.metrics[k] - old_metrics[k], 6) for k in METRICS if k in old_metrics}
        if delta:
            parts.append("Measured change from this parent's ancestor (same training panel): " + json.dumps(delta))
        # The final hold window can conceal regressions earlier in an episode.
        trace = parent.artifacts.get("cooperative_diagnostics")
        if trace:
            parts.append("Constraint and temporal evidence (training only):\n" + json.dumps(trace, sort_keys=True))
        relatives = [p for p in self.database.programs.values() if p.parent_id == parent.id]
        unique = {}
        for p in sorted(relatives, key=lambda p: (p.iteration_found, p.timestamp)):
            unique[digest(p.solution)] = p
        if unique:
            history = []
            for p in list(unique.values())[-4:]:
                history.append(dict(iteration=p.iteration_found, metrics=metrics(p),
                                    delta={k: round(p.metrics[k] - parent.metrics[k], 6) for k in METRICS},
                                    change=str(p.metadata.get("changes") or "")[:350]))
            parts.append("Previous children of THIS parent; avoid repeating measured regressions:\n" + json.dumps(history))
        reference_budget = 12000
        for group in context_programs.values():
            for ref in group:
                parts.append("Archive reference training metrics: " + json.dumps(metrics(ref)))
                code = compact_code(ref.solution)
                if len(code) <= reference_budget:
                    parts.append("```python\n" + code + "\n```")
                    reference_budget -= len(code)
                else:
                    parts.append("Reference code omitted to keep the parent and measured feedback in focus.")
        if failed_attempts:
            failed = failed_attempts[-1]
            parts.append("Generation/evaluation error to repair:\n" + json.dumps({
                "metadata": failed.get("metadata"), "metrics": failed.get("metrics")}, default=str))
            code = failed.get("solution") or ""
            if code and len(code) <= 20000:
                parts.append("Complete failed candidate:\n```python\n" + code + "\n```")
        if self._local_edit_mode():
            parts.append("""Return only one or more exact SEARCH/REPLACE blocks in this form:
<<<<<<< SEARCH
text copied exactly from the parent program
=======
replacement text
>>>>>>> REPLACE
Keep each edit local and preserve unrelated working code. Briefly name the single mechanism changed in a code comment. Handle empty selections, route completion and zero norms. Use only observations, public config and within-episode memory.""")
        else:
            parts.append("Return one complete executable Python file in a code block. Briefly name the single mechanism changed in a code comment. Handle empty selections, route completion and zero norms. Use only observations, public config and within-episode memory.")
        task = self.config.benchmark_config["coopbench"]["settings"]["task"]
        system = self.config.context_builder.system_message + f"""
\nQUALITY-PRESERVING QD REFINEMENT:
Continuous quality is {QUALITY_FORMULAS[task]}. Episode quality averages the final hold window.
Success count remains the first objective. Preserve it before reducing geometric/tracking error.
{TASK_HINTS.get(task, '')}
The whole observation matrix is available and row positions share one reference frame.
Teammate slots are distance-sorted rather than permanent identities. Forces are accelerations.
Guard empty selections, zero norms, and completed finite routes. np.where evaluates both branches.
"""
        return dict(system=system, user="\n\n".join(parts))

    def _candidate_rejection(self, parent, child_metrics):
        """Use remaining attempts for material regressions or stalled proposals."""
        operator = getattr(self.database, "coop_sample", {}).get("operator")
        if operator in {None, "structural_pilot", "diverse"}:
            return None
        # Before geometry is solved, non-monotonic stepping stones belong in
        # the QD archive. Once every scene reaches its geometric goal, spend
        # retries on safety repairs that preserve that hard-won reachability.
        if operator == "feasibility":
            sample = getattr(self.database, "coop_sample", {})
            if sample.get("beam") == "restart":
                return None
            if sample.get("geometry_solved", False):
                child_raw = float(child_metrics.get("raw_success_rate", 0))
                parent_raw = float(parent.metrics.get("raw_success_rate", 0))
                if child_raw + 1e-9 < parent_raw:
                    return ("FEASIBILITY_GATE: preserve the parent's all-scene geometric reachability "
                            f"before optimizing safety; parent raw_success={parent_raw}, "
                            f"candidate raw_success={child_raw}. Make one smaller local repair.")
                child_collision = float(child_metrics.get("collision_rate", 1))
                parent_collision = float(parent.metrics.get("collision_rate", 1))
                if child_raw >= .999 and child_collision >= parent_collision - 1e-9:
                    return ("FEASIBILITY_GATE: reachability was preserved but episode-wide contact "
                            f"fraction did not improve; parent={parent_collision}, "
                            f"candidate={child_collision}. Try one different local scheduling repair.")
            return None
        candidate = tuple(float(child_metrics.get(key, float("-inf"))) for key in OBJECTIVES)
        incumbent = tuple(float(parent.metrics.get(key, float("-inf"))) for key in OBJECTIVES)
        child_success = float(child_metrics.get("success_count", 0))
        parent_success = float(parent.metrics.get("success_count", 0))
        child_quality = float(child_metrics.get("mean_quality", float("-inf")))
        parent_quality = float(parent.metrics.get("mean_quality", float("-inf")))
        child_worst = float(child_metrics.get("worst_quality", float("-inf")))
        parent_worst = float(parent.metrics.get("worst_quality", float("-inf")))
        if (operator in {"refine", "recombine"} and parent_success >= 8 and
                parent_worst >= .999 and child_success >= 8):
            return None
        if candidate < incumbent:
            return ("QUALITY_GATE: candidate regressed in the unchanged lexicographic objectives "
                    f"{OBJECTIVES}; parent={incumbent}, candidate={candidate}. Repair the measured regression.")
        if operator in {"refine", "recombine"} and candidate == incumbent:
            child_continuous = (float(child_metrics.get("worst_quality", float("-inf"))), child_quality)
            parent_continuous = (float(parent.metrics.get("worst_quality", float("-inf"))), parent_quality)
            if child_continuous <= parent_continuous:
                return ("QUALITY_GATE: score bins tied but continuous worst/mean quality did not improve; "
                        f"parent={parent_continuous}, candidate={child_continuous}. "
                        "Try a different focused mechanism.")
        return None

    def _process_iteration_result(self, result, iteration, checkpoint_callback=None, verbose=True):
        super()._process_iteration_result(result, iteration, checkpoint_callback, verbose)
        sample = dict(getattr(self.database, "coop_sample", {}))
        child = result.child_program_dict or {}
        append(Path(self.output_dir) / "proposal_audit.jsonl", dict(iteration=iteration,
               **sample, error=result.error, attempts=result.attempts_used,
               child_id=child.get("id"), child_metrics=child.get("metrics")))


def register():
    from skydiscover.search.registry import register_controller, register_database
    register_database("adaptive_hqd", CooperativeQDDatabase)
    register_controller("adaptive_hqd", CooperativeQDController)
