"""Exercise real physics, pilot freeze, formal proposals and interrupted resume offline."""
import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from coopbench import ROOT
from coopbench.run import run
from coopbench.storage import atomic, source_hash
from skydiscover.llm.base import LLMResponse


async def check(output):
    source = (ROOT / 'coopbench/initial_program.py').read_text()
    count = 0
    async def generate(*args, **kwargs):
        nonlocal count
        count += 1
        variant = source.replace('actions = -1.5 * v', f'actions = -{.15 + .13 * count:.4f} * p - 1.5 * v')
        return LLMResponse(text='```python\n' + variant + '\n```')
    args = SimpleNamespace(output=output/'run', task='aggregation', method='adaptive_hqd', model='oss',
                           seed=42, total=6, pilot=3, smoke=True, resume=False, optimized=True,
                           skip_test=False, api_base='http://127.0.0.1:1/v1')
    from coopbench.optimization import CooperativeQDController
    record = CooperativeQDController.record
    def stop_after_pilot(self, iteration, phase, error, callback):
        record(self, iteration, phase, error, callback)
        if iteration == 3:
            self.shutdown_event.set()
    with patch('skydiscover.llm.llm_pool.LLMPool.generate', side_effect=generate):
        with patch.object(CooperativeQDController, 'record', stop_after_pilot):
            try:
                await run(args)
            except RuntimeError as exc:
                if 'Search stopped early' not in str(exc):
                    raise
        assert json.loads((args.output/'status.json').read_text())['iteration'] == 3
        args.resume = True
        await run(args)
        before = count
        await run(args)
        assert count == before, 'Completed resume generated extra candidates'
    audit = [json.loads(line) for line in (args.output/'proposal_audit.jsonl').read_text().splitlines()]
    assert [row['iteration'] for row in audit] == list(range(1,7))
    rejected = [row for row in audit if row['error']]
    assert all('FEASIBILITY_GATE' in row['error'] or 'QUALITY_GATE' in row['error']
               for row in rejected), audit
    assert any(row.get('operator') == 'feasibility' for row in audit), audit
    result = json.loads((args.output/'result.json').read_text())
    assert result['completed'] == 6 and result['smoke'] and result['final_valid']
    atomic(output/'checks.json',dict(passed=True, diagnostic_only=True, source_hash=source_hash(),
                                    generated=count, pilot_formal_transition=True, interrupted_resume=True,
                                    completed_resume=True, gated_slots=len(rejected), result=result['test']))
    print('OPTIMIZED PREFLIGHT PASSED', flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    options=parser.parse_args()
    asyncio.run(check(options.output))
