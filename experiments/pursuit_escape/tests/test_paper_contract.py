"""Offline contract checks: counts, toggles and original VMAS physics.

No model request, optimization, checkpoint or research result is produced.
"""
from collections import Counter
from dataclasses import asdict
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from skydiscover.config import Config
from vmas_suite import ROOT, TASK_NAME
from vmas_suite.ablation import METHODS, configure, AblationQDDatabase
from vmas_suite.budget import TOTAL_SLOTS, PILOT_SLOTS, STAGE_TARGETS
from vmas_suite.configuration import configuration
from vmas_suite.environment import task_config, make_env, observations, step_actions
from vmas_suite.protocol import validation_scenes
from vmas_suite.parameters import parameters, ROLE_PROFILES
from vmas_suite import common_panel, ablation_panel


class PaperContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_effective_models_and_ablation_switches(self):
        self.assertEqual((TOTAL_SLOTS,PILOT_SLOTS,STAGE_TARGETS),(100,30,(30,60,90,100)))
        for role in ("runner","pursuer"):
            for method in METHODS:
                raw=configure(method,TASK_NAME,role,42,"unused-run","unused-schedule","source")
                config=Config.from_dict(raw)
                db=config.search.database
                self.assertEqual(config.max_iterations,100)
                self.assertEqual(raw['llm']['max_tokens'],16000)
                self.assertEqual(raw['llm']['temperature'],.7)
                self.assertEqual(raw['llm']['top_p'],.95)
                self.assertTrue(raw['llm']['extra_body']['chat_template_kwargs']['enable_thinking'])
                self.assertEqual(db.ablation_success_only,method=='qd_success_only')
                self.assertEqual(db.ablation_no_pilot,method=='qd_no_pilot')
                archive=AblationQDDatabase("paper-contract",db)
                if method=='qd_no_pilot':
                    archive._assert_no_pilot()
                    self.assertEqual(archive.adaptive_pilot_records,[])
                    self.assertEqual(archive.behavior_descriptor_bins,3)
            ada=configuration('ada',TASK_NAME,role,42,'unused-run','unused-schedule','source')
            self.assertEqual(ada['llm']['max_tokens'],32000)
            self.assertEqual((ada['llm']['temperature'],ada['llm']['top_p']),(.7,.95))
            self.assertTrue(ada['llm']['extra_body']['chat_template_kwargs']['enable_thinking'])

    def test_validation_interpretation_and_override(self):
        with patch.dict(os.environ,{},clear=False):
            os.environ.pop('QDEVOLVE_PURSUIT_VALIDATION_SEEDS',None)
            self.assertEqual(2*4*len(validation_scenes()),24)
            os.environ['QDEVOLVE_PURSUIT_VALIDATION_SEEDS']='2000,2001,2002,2003,2004,2005'
            self.assertEqual(4*len(validation_scenes()),24)
            os.environ['QDEVOLVE_PURSUIT_VALIDATION_SEEDS']='22100'
            with self.assertRaises(ValueError):validation_scenes()

    def test_improved_marl_numeric_settings(self):
        self.assertEqual(ROLE_PROFILES['ippo'],dict(runner='A',pursuer='B'))
        self.assertEqual(parameters('ippo','runner').learning_rate,1e-4)
        self.assertEqual(parameters('ippo','pursuer').gamma,.999)
        self.assertEqual(parameters('qmix','runner').epsilon_decay_steps,500000)
        self.assertEqual(parameters('qmix','pursuer').epsilon_decay_steps,1000000)

    def test_closed_panel_counts_and_role_balance(self):
        entries=[]
        for index,method in enumerate(common_panel.METHODS):
            roles={r:dict(role=r,kind='program',program='unused-policy.py',
                         name=f'{method}-{r}',sha256=f'{index*2+i:064x}')
                   for i,r in enumerate(common_panel.ROLES)}
            entries.append(dict(method=method,seed=42,roles=roles))
        manifest=common_panel.build_manifest(entries,task_config(),'contract-source')
        fixtures=manifest['fixtures']
        phases=Counter(f['phase'] for f in fixtures)
        self.assertEqual(phases,dict(official=320,crossplay=168))
        cross=[f for f in fixtures if f['phase']=='crossplay']
        self.assertEqual(len(cross)*2,336)
        # Eight methods contribute exactly 42 appearances each in the same pool.
        counts=Counter()
        for f in cross:
            for role in common_panel.ROLES:
                counts[f[role+'_member']]+=1
        self.assertEqual(sorted(counts.values()),[42]*8)

    def test_original_physics_and_observation_interface(self):
        task=task_config()
        self.assertEqual((task.n_pursuers,task.horizon,task.hold_steps),(2,220,8))
        env=make_env(task,[20,21])
        try:
            obs=observations(env)
            self.assertEqual(obs.shape,(2,3,122))
            for _ in range(5):
                obs,_,_,_=step_actions(env,np.zeros((2,3),dtype=np.int64))
                self.assertTrue(all(torch.isfinite(o).all() for o in obs))
        finally:
            if hasattr(env,'close'):env.close()

    def test_ablation_uses_the_same_declared_peers_for_all_conditions(self):
        task=asdict(task_config())
        def roles(name):
            return {role:dict(role=role,name=f'{name}-{role}',program='unused.py',sha256=name)
                    for role in common_panel.ROLES}
        peers=[dict(method=m,seed=7,roles=roles(m)) for m in ablation_panel.PEER_METHODS]
        reference=dict(task=task,peer_seed=7,peers=peers,panel_manifest_id='frozen-reference')
        entries=[dict(variant=v,seed=11,roles=roles(v)) for v in ablation_panel.VARIANTS]
        manifest=ablation_panel.build_manifest(entries,task,'source',reference,seeds=[11])
        self.assertEqual(len(manifest['fixtures']),4*82)
        cross=[f for f in manifest['fixtures'] if f['phase']=='crossplay']
        self.assertEqual({f['peer_seed'] for f in cross},{7})
        for v in ablation_panel.VARIANTS:
            own=[f for f in cross if f['candidate']==f'{v}/seed11']
            self.assertEqual(len(own),42)
            self.assertEqual(Counter(f['peer_method'] for f in own),dict.fromkeys(ablation_panel.PEER_METHODS,6))


if __name__=='__main__':unittest.main()
