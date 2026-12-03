"""Adapters for the public PyQuaticus/MCTF baseline policies.

The public PyQuaticus policies are agent-level controllers.  MCTFEvolve's
evaluator, however, evaluates one team policy object at a time, so this module
builds a team adapter around the official attacker/defender/heuristic classes.
"""

from __future__ import annotations

from typing import Any, Iterable


class OfficialBaselineTeam:
    """Run a public PyQuaticus baseline team inside the live environment."""

    DEFAULT_ROLE_PATTERN = ("attacker", "defender", "attacker")
    supports_afp_actions = True

    def __init__(
        self,
        env: Any,
        *,
        baseline: str,
        mode: str = "competition_easy",
        action_space: str = "discrete",
        role_pattern: Iterable[str] | None = None,
    ) -> None:
        self.env = env
        self.baseline = str(baseline).strip().lower()
        self.mode = str(mode).strip().lower()
        self.action_space = str(action_space).strip().lower()
        if self.action_space not in {"discrete", "continuous", "afp"}:
            raise ValueError(f"Unsupported official baseline action space {action_space!r}")
        self.continuous = self.action_space == "continuous"
        self.role_pattern = tuple(
            str(role).strip().lower() for role in (role_pattern or self.DEFAULT_ROLE_PATTERN)
        )
        if not self.role_pattern:
            raise ValueError("role_pattern must contain at least one role")
        self._policies: dict[str, Any] = {}

    def _role_for(self, agent_id: str) -> str:
        if self.baseline in {"noop", "no_op"}:
            return "noop"
        if self.baseline in {"attack", "attacker", "all_attack"}:
            return "attacker"
        if self.baseline in {"defend", "defender", "all_defend"}:
            return "defender"
        if self.baseline in {"heuristic", "combined", "heuristic_ctf"}:
            return "combined"
        if self.baseline in {"mixed", "role_mix", "mixed_roles"}:
            team_index = self._team_index(agent_id)
            return self.role_pattern[team_index % len(self.role_pattern)]
        raise ValueError(
            "Unknown official baseline {!r}; expected noop, attack, defend, "
            "heuristic, or mixed".format(self.baseline)
        )

    def _team_index(self, agent_id: str) -> int:
        from pyquaticus.envs.pyquaticus import Team

        for team in (Team.BLUE_TEAM, Team.RED_TEAM):
            team_ids = [str(value) for value in self.env.agent_ids_of_team[team]]
            if agent_id in team_ids:
                return team_ids.index(agent_id)
        raise ValueError(f"Agent {agent_id!r} is not present in the environment")

    def _build_policy(self, agent_id: str) -> Any:
        role = self._role_for(agent_id)
        if role == "noop":
            return None

        if role == "attacker":
            from pyquaticus.base_policies.base_attack import BaseAttacker

            return BaseAttacker(
                agent_id,
                self.env,
                continuous=self.continuous,
                mode=self.mode,
            )
        if role == "defender":
            from pyquaticus.base_policies.base_defend import BaseDefender

            return BaseDefender(
                agent_id,
                self.env,
                continuous=self.continuous,
                mode=self.mode,
            )
        if role == "combined":
            from pyquaticus.base_policies.base_combined import Heuristic_CTF_Agent

            if self.mode not in {"easy", "medium", "hard", "nothing"}:
                raise ValueError(
                    "Heuristic_CTF_Agent does not support mode {!r}".format(self.mode)
                )
            return Heuristic_CTF_Agent(
                agent_id,
                self.env,
                continuous=self.continuous,
                mode=self.mode,
            )
        raise AssertionError(f"Unhandled official baseline role {role!r}")

    def _policy_for(self, agent_id: str) -> Any:
        if agent_id not in self._policies:
            self._policies[agent_id] = self._build_policy(agent_id)
        return self._policies[agent_id]

    def compute_action(
        self,
        agent_id: str,
        full_obs_normalized: dict,
        full_obs: dict,
        global_state: dict,
        config: dict,
    ) -> Any:
        policy = self._policy_for(agent_id)
        if policy is None:
            if self.action_space == "continuous":
                return (0.0, 0.0)
            return 16

        # Official BaseAgentPolicy classes consume the complete observation
        # dictionary and an info dictionary containing the live global state.
        agent_info = {
            str(other_id): {"global_state": global_state}
            for other_id in self.env.players
        }
        return policy.compute_action(full_obs, agent_info)
