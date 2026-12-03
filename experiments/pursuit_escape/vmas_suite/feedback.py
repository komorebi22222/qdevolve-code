"""Task-specific measured feedback with roster-scoped edit memory."""
import hashlib
import json
from skydiscover.context_builder.default import DefaultContextBuilder
from skydiscover.context_builder.utils import prog_attr
from vmas_suite.configuration import OBJECTIVES


def evidence(program):
    return (prog_attr(program,"artifacts",{}) or {}).get("vmas_evidence",{})


def quality(program, objectives=OBJECTIVES):
    m=prog_attr(program,"metrics",{}) or {}
    return tuple(m.get(k,-1) for k in objectives)


def measured_delta(parent,child,role,objectives=OBJECTIVES):
    before=evidence(parent)
    after=(child or {}).get("artifacts",{}).get("vmas_evidence",{})
    if not before or before.get("evaluation_signature")!=after.get("evaluation_signature"):
        return dict(comparable=False)
    opponent="pursuer" if role=="runner" else "runner"
    lookup={(r[opponent],r["seed"]):r for r in before["games"]}
    gains=[];losses=[]
    for row in after["games"]:
        key=(row[opponent],row["seed"]);old=lookup.get(key)
        if old is None:continue
        change=int(row["roles"][role]["win"])-int(old["roles"][role]["win"])
        if change>0:gains.append(dict(opponent=key[0],seed=key[1]))
        if change<0:losses.append(dict(opponent=key[0],seed=key[1]))
    return dict(comparable=True,parent_quality=list(quality(parent,objectives)),
                child_quality=[child.get("metrics",{}).get(k) for k in objectives],
                gained_matches=gains,lost_matches=losses)


class FeedbackBuilder(DefaultContextBuilder):
    def build_prompt(self,current_program=None,context=None,**kwargs):
        context=context or {}
        label,parent=next(iter(current_program.items())) if isinstance(current_program,dict) else ("",current_program)
        if parent is None:return super().build_prompt(current_program,context,**kwargs)
        runtime=context.get("vmas_feedback",{})
        ev=evidence(parent)
        settings=self.config.benchmark_config["vmas_task"]
        role=settings["role"]
        objectives=settings.get("quality_objectives",OBJECTIVES)
        phase=runtime.get("phase","search")
        signature=ev.get("evaluation_signature")
        memory=[r for r in runtime.get("memory",[]) if r.get("signature")==signature][-4:]
        guide=("Follow the requested structural style; pilot diversity is primary. The descriptor pair is not frozen."
               if phase=="pilot" else "Improve the weakest matchup with one coherent change, preserving the requested niche and successful behaviors.")
        if settings.get("ablation",{}).get("success_only"):
            guide += (" Optimize overall win_rate only. Worst-opponent win rate, speed and combined_score "
                      "are diagnostics, never additional objectives or performance tiebreaks.")
        sections=["Quality order (maximize lexicographically): "+" -> ".join(objectives),
                  "Search phase: "+phase+"\n"+str(label),guide,
                  "Parent metrics: "+json.dumps(prog_attr(parent,"metrics",{})),
                  "Grid: "+json.dumps(runtime.get("grid",{})),
                  "Measured matches: opponent | seed | won | terminal event | step | separation | collisions"]
        trajectory_budget=2
        for r in ev.get("games",[]):
            opponent=r["pursuer" if role=="runner" else "runner"]
            sections.append(f"{opponent} | {r['seed']} | {r['roles'][role]['win']} | {r['terminal_event']} | {r['steps']} | {r['terminal_separation']:.3f} | {r['collisions']}")
            sections.append(f"Contact fraction {r.get('visible_contact_fraction',0):.2f}; closest separation "
                            f"{r.get('closest_separation',0):.3f}; hold interruptions {r.get('hold_interruptions',{})}.")
            if not r["roles"][role]["win"] and trajectory_budget:
                trajectory_budget-=1
                samples=r.get("trajectory_samples",[])
                sections.append("Sampled runner trajectory (not full causal attribution): "+json.dumps(samples[:2]+samples[-2:]))
        sections.append("Behavior metrics use fixed rule probes, not the changing league roster. Metric standard deviations are across probe games.")
        sections.append("Recent comparable edits: "+json.dumps(memory))
        comparable=[r for r in runtime.get("memory",[]) if r.get("signature")==signature]
        if phase!="pilot" and len(comparable)>=8 and not any(r["improved"] for r in comparable[-8:]):
            sections.append("Plateau: last 8 comparable slots did not improve global quality. Test a distinct mechanism grounded in failed matchups; this is not proof of optimality.")
        if context.get("errors"):sections.insert(0,"Repair feedback: "+str(context["errors"])[:4000])
        support="\n".join(sections)[:16000]
        references=[];seen={hashlib.sha256(parent.solution.encode()).hexdigest()};remaining=20000
        for title,programs in context.get("other_context_programs",{}).items():
            for p in programs:
                code=prog_attr(p,"solution","");sha=hashlib.sha256(code.encode()).hexdigest()
                if sha in seen or len(code)>remaining:continue
                seen.add(sha);remaining-=len(code)
                references.append(str(title)+" "+str(prog_attr(p,"metrics",{}))+"\n```python\n"+code+"\n```")
        user=support+"\nReferences:\n"+"\n".join(references)+"\nEditable parent (complete):\n```python\n"+parent.solution+"\n```\n"
        user+=("Return SEARCH/REPLACE diff blocks matching the parent exactly: <<<<<<< SEARCH, original lines, "
               "=======, replacement lines, >>>>>>> REPLACE (each delimiter on its own line). "
               "Do not replace observations, physical rules or the evaluator. Keep Policy.act returning integer 0..16.")
        if not self.config.diff_based_generation:
            user += " This run requires a complete runnable replacement inside a python code fence instead of diffs."
        self.last_audit=dict(phase=phase,parent_id=parent.id,signature=signature,parent_complete=True)
        return dict(system=self._get_system_message(),user=user)
