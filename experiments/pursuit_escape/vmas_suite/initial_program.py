# EVOLVE-BLOCK-START
import math
import numpy as np


class Policy:
    """One instance per agent and episode; only local observations are supplied."""
    def __init__(self):
        self.last_target = None

    def act(self, observation, step, config):
        o = np.asarray(observation)
        enemies = o[10:60].reshape(10,5)
        enemies = enemies[enemies[:,4]>.5]
        pursuer = config["role"] == "pursuer"
        pos = o[:2]*2.5
        v = o[2:4]
        if pursuer:
            if len(enemies):
                target = enemies[0,:2]*5 + .45*enemies[0,2:4]*2
                self.last_target = pos+target
            elif self.last_target is not None:
                target = self.last_target-pos
            else:
                angle = .055*step+config["agent_id"]*2*math.pi/config["team_size"]
                target = np.array([math.cos(angle),math.sin(angle)])-.2*pos
        else:
            target = o[4:6]*5 if config["escape_mode"]=="extraction" else -.1*pos
            for enemy in enemies:
                delta = enemy[:2]*5
                d = max(np.linalg.norm(delta),.1)
                target -= .65*delta/(d*d)
            if np.linalg.norm(target)<.05 and config["escape_mode"]=="survival":
                target = np.array([math.cos(step*.08),math.sin(step*.08)])
        rays = o[110:122]
        for k,d in enumerate(rays):
            if d<.35:
                target -= (1-d/.35)*np.array([math.cos(k*math.pi/6),math.sin(k*math.pi/6)])
        target -= .5*v
        norm = np.linalg.norm(target)
        if norm<.08:
            return 0
        direction = int(round(math.atan2(target[1],target[0])/(math.pi/4)))%8
        return 1+direction+(8 if norm>.5 else 0)
# EVOLVE-BLOCK-END
