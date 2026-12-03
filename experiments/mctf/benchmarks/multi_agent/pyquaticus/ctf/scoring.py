"""Competition-style scoring helpers for Pyquaticus CTF.

The primary ordering follows the MCTF/Pyquaticus tournament intuition:
captures dominate grabs, grabs dominate collision safety, and dense signals are
kept tiny so they only break ties during evolution.
"""

from __future__ import annotations

CAPTURE_WEIGHT = 1_000_000.0
GRAB_WEIGHT = 1_000.0
COLLISION_WEIGHT = 1.0
DENSE_TIEBREAK_SCALE = 1.0e-4


def compute_competition_score_components(
    *,
    blue_captures: float,
    red_captures: float,
    blue_grabs: float,
    red_grabs: float,
    blue_tags: float,
    red_tags: float,
    blue_collisions: float,
    red_collisions: float,
    blue_auto_tags: float,
    red_auto_tags: float,
    blue_offense_pressure: float = 0.0,
    red_offense_pressure: float = 0.0,
    blue_return_pressure: float = 0.0,
    red_return_pressure: float = 0.0,
    blue_risk_control: float = 0.0,
    red_risk_control: float = 0.0,
) -> dict[str, float]:
    capture_margin = float(blue_captures) - float(red_captures)
    grab_margin = float(blue_grabs) - float(red_grabs)
    collision_margin = float(red_collisions) - float(blue_collisions)
    tag_margin = float(blue_tags) - float(red_tags)
    auto_tag_margin = float(red_auto_tags) - float(blue_auto_tags)
    offense_margin = float(blue_offense_pressure) - float(red_offense_pressure)
    return_margin = float(blue_return_pressure) - float(red_return_pressure)
    risk_margin = float(blue_risk_control) - float(red_risk_control)

    official_score = (
        CAPTURE_WEIGHT * capture_margin
        + GRAB_WEIGHT * grab_margin
        + COLLISION_WEIGHT * collision_margin
    )
    dense_tiebreak = (
        20.0 * capture_margin
        + 5.0 * grab_margin
        + 2.0 * tag_margin
        + 0.5 * collision_margin
        + 1.0 * auto_tag_margin
        + 2.5 * offense_margin
        + 2.5 * return_margin
        + 1.5 * risk_margin
    )
    combined_score = official_score + DENSE_TIEBREAK_SCALE * dense_tiebreak

    return {
        "combined_score": float(combined_score),
        "competition_official_score": float(official_score),
        "competition_dense_tiebreak": float(dense_tiebreak),
        "competition_capture_margin": float(capture_margin),
        "competition_grab_margin": float(grab_margin),
        "competition_collision_margin": float(collision_margin),
        "competition_tag_margin": float(tag_margin),
        "competition_auto_tag_margin": float(auto_tag_margin),
        "competition_offense_margin": float(offense_margin),
        "competition_return_margin": float(return_margin),
        "competition_risk_margin": float(risk_margin),
    }
