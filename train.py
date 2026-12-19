# Concepts used: PPO (Schulman et al. 2017) with one policy shared by all intersections (Gupta et al. 2017).
"""Train the shared signal policy, then compare it with fixed-time, max-pressure and max-pressure + ambulance
pre-emption on held-out seeds at three traffic levels.

  python train.py               # train (resumes from runs/ppo/latest.zip) then evaluate
  python train.py --eval-only
"""
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from agents import GridAgents, evaluate, fixed_time, max_pressure, max_pressure_ev, policy_ctrl

TSEED = int(os.environ.get("TRAIN_SEED", 0))           # extra training seeds go to runs/ppo_seedN, results/comparison_seedN.json
RUN = Path(__file__).resolve().parent / "runs" / ("ppo" if TSEED == 0 else f"ppo_seed{TSEED}")
STEPS = 3_000_000
SEEDS = list(range(500, 510))
LEVELS = {"light": 0.08, "medium": 0.12, "heavy": 0.16}


def train():
    RUN.mkdir(parents=True, exist_ok=True)
    env = GridAgents(n_worlds=4, n=3, seed=TSEED)
    latest = RUN / "latest.zip"
    if latest.exists():
        model = PPO.load(latest, env=env, device="cpu")
    else:
        model = PPO("MlpPolicy", env, n_steps=128, batch_size=1152, n_epochs=5, learning_rate=3e-4, gamma=0.95,
                    gae_lambda=0.9, ent_coef=0.01, policy_kwargs=dict(net_arch=[64, 64]), verbose=0, seed=TSEED, device="cpu")
    done = model.num_timesteps
    t0 = time.time()
    while model.num_timesteps < STEPS:
        model.learn(200_000, reset_num_timesteps=False)
        model.save(latest)
        r = evaluate(policy_ctrl(model), SEEDS[:3], demand=0.12)
        print(f"{model.num_timesteps:>9,} steps  {time.time() - t0:6.0f} s  medium: delay {np.mean([x['delay'] for x in r]):5.1f} s,"
              f" ambulance delay {np.mean([x['ev_delay'] for x in r]):5.1f} s", flush=True)
    model.save(RUN / "final.zip")
    return model


def table(model):
    ctrls = {"fixed-time": fixed_time, "max-pressure": max_pressure, "max-pressure + pre-emption": max_pressure_ev,
             "learned (shared PPO)": policy_ctrl(model)}
    res = {}
    for lvl, dem in LEVELS.items():
        for name, c in ctrls.items():
            r = evaluate(c, SEEDS, demand=dem)
            res[f"{lvl}|{name}"] = {k: float(np.mean([x[k] for x in r])) for k in ("delay", "trips", "ev_delay", "ev_max", "ev_stop_s")}
            m = res[f"{lvl}|{name}"]
            print(f"{lvl:7s} {name:28s} delay {m['delay']:6.1f} s  trips {m['trips']:6.0f}  ambulance delay {m['ev_delay']:5.1f} s (worst {m['ev_max']:5.1f})")
    # generalisation: the same policy on a 4x4 grid it never saw
    for name, c in (("max-pressure + pre-emption", max_pressure_ev), ("learned (shared PPO)", policy_ctrl(model))):
        r = evaluate(c, SEEDS, n=4, demand=0.12)
        res[f"4x4 medium|{name}"] = {k: float(np.mean([x[k] for x in r])) for k in ("delay", "trips", "ev_delay", "ev_max", "ev_stop_s")}
        m = res[f"4x4 medium|{name}"]
        print(f"4x4 med {name:28s} delay {m['delay']:6.1f} s  trips {m['trips']:6.0f}  ambulance delay {m['ev_delay']:5.1f} s")
    Path("results").mkdir(exist_ok=True)
    json.dump(res, open("results/comparison.json" if TSEED == 0 else f"results/comparison_seed{TSEED}.json", "w"), indent=1)


if __name__ == "__main__":
    model = PPO.load(RUN / "final.zip") if "--eval-only" in sys.argv else train()
    table(model)
