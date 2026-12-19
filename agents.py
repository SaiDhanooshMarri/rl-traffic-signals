# Concepts used: parameter sharing across homogeneous agents (Gupta et al. 2017), decentralised execution with local
# observations, max-pressure control (Varaiya 2013), emergency-vehicle signal pre-emption (standard traffic practice).
"""Multi-agent wrapper and baseline controllers.

* Every intersection is one agent. All agents share ONE policy network (parameter sharing), so a 3x3 grid gives
  9 samples per decision and the policy can be dropped onto any grid size.
* Decisions every 10 s (7 s of green after a 3 s yellow at least).
* Local observation (20 numbers): queues on the 4 approaches, vehicles still driving in, the load of the 4 links
  traffic would enter, phase one-hot, time in phase, yellow flag, ambulance proximity on each approach.
* Local reward: minus the vehicles queued on its approaches (scaled), minus a large term for every ambulance
  stopped at its approaches.
"""
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from sim import CAP, DIRS, Grid

DECISION = 10
OBS = 20
EV_W = 4.0


def local_obs(g, x, y):
    o = []
    o += [g.queue(x, y, d) / CAP for d in DIRS]
    o += [len(g.links[(x, y, d)].moving) / CAP for d in DIRS]
    o += [g.downstream_load(x, y, d) / CAP for d in DIRS]
    o += [1.0 - g.phase[x][y], float(g.phase[x][y])]
    o += [min(g.since[x][y], 60) / 60.0, float(g.yellow[x][y] > 0)]
    o += [g.ev_near(x, y, d) for d in DIRS]
    return o


def local_reward(g, x, y):
    q = sum(g.queue(x, y, d) for d in DIRS)
    ev = sum(1 for d in DIRS for v in g.links[(x, y, d)].queue if v.ev)
    return -(q / 20.0) - EV_W * ev


def run_decision(g, acts):
    """Apply acts (n x n), simulate DECISION seconds, return summed per-agent rewards."""
    g.set_phases(acts)
    r = np.zeros((g.n, g.n))
    for _ in range(DECISION):
        g.step()
        for x in range(g.n):
            for y in range(g.n):
                r[x, y] += local_reward(g, x, y)
    return r / DECISION


class GridAgents(VecEnv):
    """n_worlds independent grids, each with n*n agents, flattened into one VecEnv of n_worlds*n*n 'envs'."""

    def __init__(self, n_worlds=4, n=3, seed=0, **grid_kw):
        self.worlds = [Grid(n=n, seed=seed + 1000 * i, **grid_kw) for i in range(n_worlds)]
        self.n, self.k = n, n * n
        self.seed_ctr = seed
        self.acts = None
        super().__init__(n_worlds * self.k, spaces.Box(-1, 2, (OBS,), np.float32), spaces.Discrete(2))

    def _obs(self):
        return np.array([local_obs(g, x, y) for g in self.worlds for x in range(self.n) for y in range(self.n)],
                        np.float32)

    def reset(self):
        for g in self.worlds:
            self._new_episode(g)
        return self._obs()

    def _new_episode(self, g):
        self.seed_ctr += 1
        g.reset(seed=self.seed_ctr)
        g.demand = g.rng.uniform(0.07, 0.17)            # train across light to heavy traffic

    def step_async(self, actions):
        self.acts = np.asarray(actions).reshape(len(self.worlds), self.n, self.n)

    def step_wait(self):
        rews, dones, infos = [], [], []
        for w, g in enumerate(self.worlds):
            r = run_decision(g, self.acts[w])
            done = g.t >= g.horizon
            rews += list(r.flatten())
            dones += [done] * self.k
            st = g.stats() if done else None
            infos += [dict(st) if st else {} for _ in range(self.k)]
        obs = self._obs()
        for w, g in enumerate(self.worlds):
            if g.t >= g.horizon:
                for j in range(self.k):
                    infos[w * self.k + j]["terminal_observation"] = obs[w * self.k + j].copy()
                    infos[w * self.k + j]["episode"] = dict(r=0.0, l=g.horizon // DECISION)
                self._new_episode(g)
        obs = self._obs()
        return obs, np.array(rews, np.float32), np.array(dones), infos

    def close(self):
        pass

    def get_attr(self, name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, name, value, indices=None):
        pass

    def env_method(self, *a, **k):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


# ---- baselines ------------------------------------------------------------------------------------------------
def fixed_time(g, cycle=40):
    """Classic fixed plan: each phase green for cycle/2 s, a simple offset along x to form a green wave."""
    return [[int(((g.t + 10 * x) // (cycle // 2)) % 2) for y in range(g.n)] for x in range(g.n)]


def max_pressure(g, margin=2):
    """Green to the phase with the larger pressure; switch only if it wins by a margin (avoids flapping)."""
    acts = []
    for x in range(g.n):
        row = []
        for y in range(g.n):
            cur = g.target[x][y]
            other = 1 - cur
            row.append(other if g.pressure(x, y, other) > g.pressure(x, y, cur) + margin else cur)
        acts.append(row)
    return acts


def max_pressure_ev(g):
    """Max pressure, but an approaching ambulance pre-empts: its approach gets green."""
    acts = max_pressure(g)
    for x in range(g.n):
        for y in range(g.n):
            ev = [g.ev_near(x, y, d) for d in DIRS]
            if max(ev) > 0:
                d = DIRS[int(np.argmax(ev))]
                acts[x][y] = 0 if d in "NS" else 1
    return acts


def policy_ctrl(model):
    def f(g):
        obs = np.array([local_obs(g, x, y) for x in range(g.n) for y in range(g.n)], np.float32)
        a, _ = model.predict(obs, deterministic=True)
        return np.asarray(a).reshape(g.n, g.n)
    return f


def evaluate(ctrl, seeds, n=3, record=None, **grid_kw):
    out = []
    for s in seeds:
        g = Grid(n=n, seed=s, **grid_kw)
        frames = []
        while g.t < g.horizon:
            run_decision(g, ctrl(g))
            if record is not None and s == seeds[0]:
                frames.append(snapshot(g))
        st = g.stats()
        st["ev_stop_s"] = g.ev_stops
        out.append(st)
        if record is not None and s == seeds[0]:
            record.extend(frames)
    return out


def snapshot(g):
    return dict(t=g.t, phase=[row[:] for row in g.phase], yellow=[[int(v > 0) for v in row] for row in g.yellow],
                q={f"{x},{y},{d}": len(lk.queue) for (x, y, d), lk in g.links.items()},
                mv={f"{x},{y},{d}": [round(1 - (at - g.t) / 16.67, 3) for at, v in lk.moving] for (x, y, d), lk in g.links.items()},
                ev={f"{x},{y},{d}": [i for i, v in enumerate(lk.queue) if v.ev] for (x, y, d), lk in g.links.items()},
                evm={f"{x},{y},{d}": [round(1 - (at - g.t) / 16.67, 3) for at, v in lk.moving if v.ev] for (x, y, d), lk in g.links.items()},
                waiting=g.waiting())
