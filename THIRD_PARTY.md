# Third-party source

The source trees are isolated snapshots of the research implementations listed
in `docs/*sources.json`. Their file-level notices are retained. Source changes
inside this release concern portability, paper configuration, launchers and
evaluation orchestration; no blanket replacement license is assigned here.

| Component | Source/version | License location |
|---|---|---|
| SkyDiscover-derived engines | Per-domain source provenance | `experiments/cooperation/licenses/SkyDiscover.LICENSE` (Apache-2.0) |
| OpenEvolve | `411fb59c886c18704caaffb611e17cf9e7d824d2` | `experiments/cooperation/licenses/openevolve.LICENSE`; pursuit runtime keeps its own LICENSE |
| ShinkaEvolve | `9912af12d423504b8d580f4179fd15f5f88b8c50` | `experiments/cooperation/licenses/ShinkaEvolve.LICENSE`; pursuit runtime keeps its own LICENSE |
| PyQuaticus | Local source dependency recorded in provenance | `experiments/mctf/pyquaticus/LICENSE` (BSD-3-Clause), AUTHORS and SPDX.spdx |

VMAS and the other installed packages retain their own licenses. OpenEvolve and
ShinkaEvolve for cooperation/MCTF are installed from pinned upstream revisions;
the pursuit domain additionally preserves a minimal locked runtime snapshot.
Shinka's two pricing CSVs and static model metadata are runtime resources,
not experiment measurements. No LLM or embedding-model weights are distributed.
