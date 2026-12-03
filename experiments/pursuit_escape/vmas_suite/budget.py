"""Shared proposal budget for the four formal ablation conditions."""

TOTAL_SLOTS = 100
PILOT_SLOTS = 30
# Opponent stages follow paper Appendix C: Pilot end, then every 30 slots, final boundary.
STAGE_TARGETS = (30, 60, 90, 100)
