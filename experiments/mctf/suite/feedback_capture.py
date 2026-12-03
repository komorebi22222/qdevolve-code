"""Passive, thread-local training evidence. No additional games or score changes."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import math
import threading

from benchmarks.multi_agent.pyquaticus.ctf import evaluator as domain
from suite.storage import digest

VERSION = "qd_feedback_v1"
ARTIFACT = "qd_training_evidence"
_active = ContextVar("mctf_feedback_capture", default=None)
_install_lock = threading.Lock()
_installed = False


def feedback_enabled(config):
    return bool(config.get("qd_feedback", {}).get("enabled", False))


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class MatchTrace:
    """Observe possession boundaries and immobilization, without inferring causes."""
    def __init__(self, env):
        _, team = domain._import_pyquaticus()
        self.indices = dict(zip(("blue", "red"), domain._team_agent_indices(env, team)))
        self.names = {agent.idx: str(key) for key, agent in env.players.items()}
        self.teams = {
            name: dict(first_grab_seconds=None, first_capture_seconds=None,
                       returns=0, lost_with_tag=0, lost_with_oob=0, other_losses=0,
                       return_seconds=[], carrier_slow_seconds=0.0, censored_carriers=0)
            for name in self.indices
        }
        self.possessions = {}
        self.previous = None
        self.events = []
        self.event_count = 0
        self.error = None

    def observe(self, env):
        if self.error:
            return
        try:
            state = env.state
            now = float(env.current_time)
            current = dict(time=now, has=list(map(bool, state["agent_has_flag"])),
                           captures=list(map(int, state["captures"])),
                           grabs=list(map(int, state["grabs"])))
            previous = self.previous
            if previous is None:
                self.previous = current
                for indices in self.indices.values():
                    for index in indices:
                        if current["has"][index]:
                            self.possessions[index] = now
                return
            dt = max(0.0, now - previous["time"])
            for team_index, (name, indices) in enumerate(self.indices.items()):
                summary = self.teams[name]
                captured = current["captures"][team_index] > previous["captures"][team_index]
                grabbed = current["grabs"][team_index] > previous["grabs"][team_index]
                if grabbed and summary["first_grab_seconds"] is None:
                    summary["first_grab_seconds"] = now
                if captured and summary["first_capture_seconds"] is None:
                    summary["first_capture_seconds"] = now
                for index in indices:
                    had, has = previous["has"][index], current["has"][index]
                    if has and not had:
                        self.possessions[index] = now
                        self.event(now, name, index, "grab")
                    if had and has and abs(float(state["agent_speed"][index])) < 0.1:
                        summary["carrier_slow_seconds"] += dt
                    if had and not has:
                        start = self.possessions.pop(index, None)
                        if captured:
                            summary["returns"] += 1
                            if start is not None:
                                summary["return_seconds"].append(now - start)
                            kind = "capture"
                        elif bool(state["agent_oob"][index]):
                            summary["lost_with_oob"] += 1
                            kind = "flag_loss_with_oob"
                        elif bool(state["agent_is_tagged"][index]):
                            summary["lost_with_tag"] += 1
                            kind = "flag_loss_with_tag"
                        else:
                            summary["other_losses"] += 1
                            kind = "flag_loss_unclassified"
                        self.event(now, name, index, kind)
            self.previous = current
        except Exception as exc:
            # Diagnostics must never turn a valid candidate into a failed evaluation.
            self.error = f"{type(exc).__name__}: {exc}"

    def event(self, now, team, index, kind):
        self.event_count += 1
        self.events.append(dict(seconds=round(now, 3), team=team,
                                agent=self.names.get(index, str(index)), event=kind))
        if len(self.events) > 10:
            self.events.pop(6)

    def finish(self):
        if self.error:
            return {"available": False, "error": self.error}
        teams = deepcopy(self.teams)
        for name, indices in self.indices.items():
            teams[name]["censored_carriers"] = sum(i in self.possessions for i in indices)
            times = teams[name].pop("return_seconds")
            teams[name]["mean_completed_return_seconds"] = sum(times) / len(times) if times else None
            teams[name]["carrier_slow_seconds"] = round(teams[name]["carrier_slow_seconds"], 3)
        return dict(available=True, teams=teams, events=self.events,
                    observed_event_count=self.event_count, event_excerpt_truncated=self.event_count > len(self.events),
                    note="Step-boundary observations; same-step transitions can be missed. At most first six/last four events shown. Tag/OOB coincidence is not causal proof. End-of-game possession is censored, not a failed return.")


class Capture:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.attempted = 0
        self.completed = 0
        self.rows = []
        self.trace = None
        self.trace_error = None


def _install():
    global _installed
    with _install_lock:
        if _installed:
            return
        simulate, build, attach = domain._simulate, domain._build_env, domain._attach_opponent_metadata

        def observed_build(*args, **kwargs):
            env = build(*args, **kwargs)
            capture = _active.get()
            if capture is not None and capture.enabled:
                try:
                    trace = MatchTrace(env)
                    capture.trace = trace
                    reset, step = env.reset, env.step

                    def observed_reset(*a, **kw):
                        result = reset(*a, **kw)
                        trace.observe(env)
                        return result

                    def observed_step(*a, **kw):
                        result = step(*a, **kw)
                        trace.observe(env)
                        return result

                    env.reset, env.step = observed_reset, observed_step
                except Exception as exc:
                    capture.trace_error = f"{type(exc).__name__}: {exc}"
            return env

        def observed_simulate(*args, **kwargs):
            capture = _active.get()
            if capture is not None:
                capture.attempted += 1
                capture.trace = None
                capture.trace_error = None
            result = simulate(*args, **kwargs)
            if capture is not None:
                capture.completed += 1
            return result

        def observed_attach(*args, **kwargs):
            result = attach(*args, **kwargs)
            capture = _active.get()
            if capture is not None and capture.enabled:
                row = deepcopy(result)
                row["process"] = capture.trace.finish() if capture.trace else {
                    "available": False, "error": capture.trace_error or "Trace unavailable"}
                capture.rows.append(row)
            return result

        domain._build_env = observed_build
        domain._simulate = observed_simulate
        domain._attach_opponent_metadata = observed_attach
        _installed = True


@contextmanager
def capture_games(enabled=False):
    # Unlike temporary global monkeypatches, this keeps timed-out evaluator threads
    # and simultaneous calibration workers from collecting each other's matches.
    _install()
    capture = Capture(enabled)
    token = _active.set(capture)
    try:
        yield capture
    finally:
        _active.reset(token)


def evidence(rows, config, opponents, stage=0):
    specs = {s["name"]: s for s in opponents}
    games = []
    for row in rows:
        name = row["opponent_strategy_name"]
        spec = specs[name]
        role = row["evaluated_role"]
        other = "red" if role == "blue" else "blue"
        identity = {k: spec[k] for k in ("name", "baseline", "mode", "action_space", "sha256",
                                         "canonical_blue_frame", "config_overrides") if k in spec}
        game = dict(opponent=name, opponent_identity=digest(identity), seed=row["seed"], role=role,
                    score_win=bool(row["win"]), capture_outcome=(
                        "win" if row["competition_capture_margin"] > 0 else
                        "loss" if row["competition_capture_margin"] < 0 else "draw"),
                    descriptors=row.get("behavior_descriptor", {}), process=row["process"])
        for field in ("combined_score", "competition_capture_margin", "competition_grab_margin",
                      "competition_dense_tiebreak", "competition_collision_margin", "steps_run"):
            game[field] = row[field]
        for field in ("captures", "grabs", "tags", "collisions", "auto_tags"):
            game[f"own_{field}"] = row[f"{role}_{field}"]
            game[f"opponent_{field}"] = row[f"{other}_{field}"]
        games.append(game)
    games.sort(key=lambda g: (g["opponent"], g["seed"], g["role"]))
    basis = {k: config.get(k) for k in (
        "pyquaticus_config", "team_size", "num_agents", "n_opponents", "action_space",
        "pass_unnormalized_global_state", "max_rollout_steps", "evaluated_role")}
    basis["matches"] = [game_key(g) for g in games]
    return dict(version=VERSION, evaluation_signature=digest(basis), stage=stage, games=games,
                scope="Training games only. One fixed-start seed per opponent does not establish robustness.")


def game_key(game):
    return (game["opponent"], game["opponent_identity"], game["seed"], game["role"])
