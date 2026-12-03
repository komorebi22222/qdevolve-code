import importlib.util
import ast
from pathlib import Path
import numpy as np

from vmas_suite import ROOT
from vmas_suite.storage import file_hash


def rule_specs(role):
    return [dict(name=f"rule_{role}_{i}", role=role, rule=i) for i in range(4)]


class RulePolicy:
    def __init__(self, style=0):
        self.style = style
        self.last = None

    def act(self, observation, step, config):
        o = observation
        pos = o[:2]*2.5
        enemies = o[10:60].reshape(10,5)
        enemies = enemies[enemies[:,4]>.5]
        if config["role"]=="pursuer":
            if len(enemies):
                target = enemies[0,:2]*5 + (0.0 if self.style==0 else .65)*enemies[0,2:4]*2
                if self.style==2:
                    side = 1 if config["agent_id"]%2 else -1
                    tangent = np.array([-target[1],target[0]])/max(np.linalg.norm(target),.01)
                    target = target+.45*side*tangent
                self.last = pos+target
            elif self.style==3 and config["escape_mode"]=="extraction":
                target = o[4:6]*5+np.array([-.5,(config["agent_id"]%2-.5)*.6])
            elif self.last is not None:
                target = self.last-pos
            else:
                angle = step*.05+config["agent_id"]*2*np.pi/config["team_size"]
                target = np.array([np.cos(angle),np.sin(angle)])-.15*pos
        else:
            target = o[4:6]*5 if config["escape_mode"]=="extraction" else -.1*pos
            repulse = np.zeros(2)
            for enemy in enemies:
                delta = enemy[:2]*5
                repulse -= delta/max(np.dot(delta,delta),.02)
            target = target+(.35+.35*self.style)*repulse
            if self.style in (2,3):
                target += (.5 if self.style==2 else -.5)*np.array([-repulse[1],repulse[0]])
            if not len(enemies) and config["escape_mode"]=="survival":
                angle = step*.035+self.style
                target += .6*np.array([np.cos(angle),np.sin(angle)])
        for k,d in enumerate(o[110:122]):
            if d<.4:
                target -= 1.4*(1-d/.4)*np.array([np.cos(k*np.pi/6),np.sin(k*np.pi/6)])
        target -= .7*o[2:4]
        for axis in (0,1):
            if abs(pos[axis])>2.15:
                target[axis] -= 1.2*np.sign(pos[axis])
        norm = np.linalg.norm(target)
        if norm<.07:return 0
        return 1+int(round(np.arctan2(target[1],target[0])/(np.pi/4)))%8+(8 if norm>.4 else 0)


def validate_source(source):
    """Reject accidental privilege/I/O use; this is not an OS security sandbox."""
    blocked={"open","eval","exec","compile","__import__","globals","locals","vars",
             "getattr","setattr","delattr","dir","input","breakpoint"}
    forbidden_attrs={"load","save","loadtxt","savetxt","genfromtxt","fromfile","tofile",
                     "memmap","ctypes","ctypeslib","random","f2py","source","get_include"}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module or ""]
            if any(m.split(".")[0] not in ("math","numpy") for m in modules):
                raise ValueError("Policy imports are limited to math and numpy")
            if any("random" in m.split(".") for m in modules):raise ValueError("Policy must be deterministic")
            if isinstance(node,ast.ImportFrom) and any(a.name in forbidden_attrs or a.name.startswith("_") for a in node.names):
                raise ValueError("Forbidden policy import")
        if isinstance(node,ast.Name) and (node.id in blocked or node.id.startswith("__")):
            raise ValueError(f"Forbidden policy name: {node.id}")
        if isinstance(node,ast.Attribute) and (node.attr in forbidden_attrs or node.attr.startswith("_")):
            raise ValueError(f"Forbidden policy attribute: {node.attr}")


def load_policy(spec):
    if "rule" in spec:
        return RulePolicy(spec["rule"])
    path = Path(spec["program"])
    if "sha256" in spec and file_hash(path)!=spec["sha256"]:
        raise ValueError("Policy snapshot changed")
    if spec.get("kind")=="marl":
        from vmas_suite.marl import NeuralPolicy
        return NeuralPolicy(spec)
    validate_source(path.read_text())
    module_spec = importlib.util.spec_from_file_location("episode_policy",path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    policy = module.Policy()
    adapter = spec.get("config_adapter")
    if adapter is None:
        return policy
    if adapter != "v2_escaping":
        raise ValueError("Unknown legacy policy adapter")
    return LegacyEscapingPolicy(policy)


class LegacyEscapingPolicy:
    """Preserve the public v2 config for unchanged, explicitly imported policies."""
    def __init__(self, policy):
        self.policy = policy

    def act(self, observation, step, config):
        if config["task"] != "pursuit_escape" or config["escape_mode"] != "extraction":
            raise ValueError("Legacy escaping policies require the matching extraction game")
        legacy = dict(config)
        legacy["task"] = "escaping"
        legacy.pop("escape_mode")
        return self.policy.act(observation, step, legacy)


def policy_spec(path, role, **metadata):
    path = Path(path).resolve()
    return dict(name=f"policy_{file_hash(path)[:12]}",program=str(path),sha256=file_hash(path),role=role,**metadata)


def public_config(task, role, agent_id):
    return dict(task=task.name,role=role,agent_id=agent_id,team_size=1 if role=="runner" else task.n_pursuers,
                horizon=task.horizon,world_size=task.world_size,visibility=task.visibility,
                catch_radius=task.catch_radius,action_count=17,escape_mode=task.escape_mode)


def checked_action(policy, obs, step, config):
    action = policy.act(obs.copy(),step,dict(config))
    if isinstance(action,bool) or not isinstance(action,(int,np.integer)) or not 0<=int(action)<17:
        raise ValueError(f"Policy.act must return integer 0..16, received {str(action)[:120]}")
    return int(action)
