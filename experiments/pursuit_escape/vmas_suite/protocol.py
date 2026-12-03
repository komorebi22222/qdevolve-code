"""Paper counts and explicit, replaceable implementation choices."""
import os

TOTAL_SLOTS = 100
PILOT_SLOTS = 30
STAGE_TARGETS = (30, 60, 90, 100)
MARL_TEAM_STEPS = 5_000_000


def validation_scenes():
    """Default: 12 games per role, 24 over a pair of role policies.

    The paper does not state whether its 24-game pursuit validation count is
    per role or across the two selected role representatives. This release
    explicitly chooses the latter. Six seeds request 24 games per role instead.
    Scene IDs are implementation defaults, not numbers specified by the paper.
    """
    raw = os.environ.get("QDEVOLVE_PURSUIT_VALIDATION_SEEDS", "2000,2001,2002")
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values or len(values) != len(set(values)) or any(v < 0 for v in values):
        raise ValueError("Validation seeds must be distinct nonnegative integers")
    if any(1000 <= v < 1400 or 22100 <= v < 22105 for v in values):
        raise ValueError("Validation scenes must exclude training and final-test scenes")
    return values
