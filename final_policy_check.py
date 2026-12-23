"""Where do the final continuous policies put their action mean? Rolls out every runs_c/study/*.pt with the mean action
and counts the steps on which the mean lies outside the actuator range [-1, 1].

    python final_policy_check.py      # ~20 s, 1 thread, needs the .pt files (not in git: python study.py --family continuous ...)

Writes runs_c/final_policies.json. The saturation in runs_c/summary.json is an average over the whole training run,
exploration noise included; this is the policy at the end of it.
"""
import json
import os

import numpy as np
import torch

from mj_cartpole import MjCartPoleEnv
from ppo_continuous import load_agent
from study import ABLATIONS

EPISODES = 40


def mean_outside(path, episodes=EPISODES, seed=54321):
    """Share of the steps with |action mean| > 1, over all steps of the episodes."""
    agent, _ = load_agent(path)
    env = MjCartPoleEnv(seed=seed)
    out = []
    with torch.no_grad():
        for _ in range(episodes):
            obs, _ = env.reset()
            end = False
            while not end:
                mu = agent.mu(torch.as_tensor(obs, dtype=torch.float32)).numpy()
                out.append(abs(float(mu[0])) > 1.0)
                obs, _, te, tr, _ = env.step(mu)
                end = te or tr
    return float(np.mean(out))


if __name__ == "__main__":
    res = {"episodes": EPISODES, "mean_outside_range": {
        tag: [round(mean_outside(os.path.join("runs_c", "study", f"{tag}_seed{s}.pt")), 4) for s in range(16)]
        for tag in ABLATIONS}}
    with open(os.path.join("runs_c", "final_policies.json"), "w") as f:
        json.dump(res, f, indent=1)
    for tag, v in res["mean_outside_range"].items():
        print(tag, v)
