"""Discovery controller for descriptor-adaptive HQD."""

from skydiscover.search.hqd.controller import HQDController


class AdaptiveHQDController(HQDController):
    """Use HQD orchestration while the database owns adaptive pilot state."""
