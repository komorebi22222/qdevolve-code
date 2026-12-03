# Cooperative source and paper alignment

The cooperative domain is an isolated source snapshot under
`experiments/cooperation`; its `skydiscover` engine is not merged with the
competitive engines. Source hashes and relative local provenance are recorded
in `cooperation_sources.json`.

The simulator, initial program, observation construction and task predicates
come from the prior portable v13 cooperative implementation. They preserve the
paper's300-step,10-robot,61-feature task interface. The later Fresh100-step
tasks and supplementary hard-v1 replacements are deliberately excluded.

Changes within this new copy:

- The test panel has200 disjoint scenes, as required by Section5.2/Appendix B.3;
  training8, validation32 and five finalists retain their source definitions.
- The public `paper.py` entry uses Qwen3.6-27B with100 slots and30 Pilot slots.
  Seed42 and numeric scene identifiers are retained source choices because
  the paper does not give exact identifiers or a multi-seed cooperative protocol.
- The existing cooperative factorial ablation implementation is included with
  a30-slot Pilot allocation. The success-only variants remove dense metrics
  from ranking, migration, candidate gates and validation tie-breaking; the
  no-Pilot variants initialize a fixed grid before the initial policy is added.
- OpenEvolve and ShinkaEvolve use native upstream orchestration from the prior
  baseline adapter. Their task worker now imports this domain's `coopbench`,
  and exact upstream revisions from Appendix B.1 are required at runtime.
  The release ships adapter code and licenses, not whole upstream repositories.
- Fixed paths to an author's Conda environments and embedding model have been
  replaced with interpreter arguments/environment variables. Credentials are
  read from environment variables; local placeholder keys are not credentials.

The paper describes experimental settings rather than supplying a runnable
configuration file. Aligning source defaults to those settings does not prove
that these defaults generated the website's reported results. This release
contains no such historical results or selected programs. Full100-slot LLM
runs have not been rerun as part of source organization.

Offline checks operate only in temporary directories and never contact the
configured model service. The task-specific QDEvolve guidance remains present
and is documented, rather than being removed during portability cleanup.
