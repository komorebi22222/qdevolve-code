"""Discovery controller for hierarchical quality-diversity search."""

from __future__ import annotations

from skydiscover.search.default_discovery_controller import DiscoveryController
from skydiscover.search.utils.discovery_utils import SerializableResult


class HQDController(DiscoveryController):
    """Expose the formal iteration number to the phase-aware HQD database."""

    async def _run_iteration(
        self,
        iteration: int,
        retry_times: int = 1,
    ) -> SerializableResult:
        set_iteration = getattr(self.database, "set_search_iteration", None)
        if callable(set_iteration):
            set_iteration(iteration)
        return await super()._run_iteration(iteration, retry_times=retry_times)
