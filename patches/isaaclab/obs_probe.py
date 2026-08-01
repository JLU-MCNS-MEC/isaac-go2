"""Shared probe: record per-dim obs stats + action stats for the first N steps."""
import json, numpy as np, torch

class Probe:
    def __init__(self, tag, n=60, out="/tmp/probe"):
        self.tag, self.n, self.out, self.i = tag, n, out, 0
        self.rows = []
    def record(self, obs, actions=None, robot=None):
        if self.i >= self.n:
            return
        o = obs["policy"] if not torch.is_tensor(obs) else obs
        o = o.detach().float()
        row = {
            "step": self.i,
            "obs_dim": int(o.shape[-1]),
            "obs_mean": [round(float(v), 4) for v in o.mean(0).cpu()],
            "obs_std":  [round(float(v), 4) for v in o.std(0).cpu()],
        }
        if actions is not None:
            a = actions.detach().float()
            row["act_mean"] = [round(float(v), 4) for v in a.mean(0).cpu()]
        if robot is not None:
            row["base_h"] = round(float(robot.data.root_pos_w[:, 2].mean()), 4)
            row["vx"] = round(float(robot.data.root_lin_vel_b[:, 0].mean()), 4)
        self.rows.append(row)
        self.i += 1
        if self.i == self.n:
            with open(f"{self.out}_{self.tag}.json", "w") as f:
                json.dump(self.rows, f)
            print(f"[PROBE] wrote {self.out}_{self.tag}.json", flush=True)
