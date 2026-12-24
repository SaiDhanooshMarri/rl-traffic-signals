"""Fair baselines: tunes the fixed-time plan and max-pressure on separate traffic (seeds 9000+), then scores the best
settings on the same held-out hours as evaluate.py (seeds 10000+). Tuned separately for each demand level.

  python tune_baselines.py            -> results/baselines_tuned.json
Concepts used: classic fixed-time coordination (cycle, split, offset); max-pressure control with minimum green.
"""
import itertools, json, time
import jax, jax.numpy as jnp, numpy as np
import controllers as C, net as netmod, sim
from evaluate import decision_pair, summarise

n = netmod.build(); st = C.add_static(sim.Static(n)); T = sim.EP_LEN // sim.DEC
GI, GJ = jnp.arange(st.S) % netmod.G, jnp.arange(st.S) // netmod.G


def fixed(p, s, age):
    cyc, left, share, ox, oy = p                                 # cycle, left-turn share, share of axis 0, offsets per block
    g = (1 - 2 * left)
    ends = jnp.cumsum(jnp.array([g * share, left, g * (1 - share), left])) * cyc
    return jnp.searchsorted(ends, (s.t + GI * ox + GJ * oy) % cyc, side="right").astype(jnp.int32).clip(0, 3)


def maxp(p, s, age):
    margin, mingreen = p[0], p[1]
    a = C.max_pressure(st, s, margin)
    return jnp.where(age >= mingreen, a, s.phase).astype(jnp.int32)


def episode(kind):
    def one(key, p, scale):
        s = sim.reset(st, key, scale)
        def body(c, _):
            s, age = c
            act = kind(p, s, age)
            age = jnp.where(act != s.phase, 0.0, age + sim.DEC)
            return (decision_pair(st, s, act)[1], age), None
        (s, _), _ = jax.lax.scan(body, (s, jnp.full(st.S, 99.0)), None, length=T)
        v = (jnp.arange(st.K)[None, :] < s.cnt[:, None]) & (s.cls == 3)
        return s.stats, v.sum(), jnp.where(v, s.dly, 0).sum(), s.cnt[:-1].sum(), s.backlog.sum()
    return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))


def run(f, params, seeds, scale, chunk=48):
    J = list(itertools.product(range(len(params)), seeds)); out = []
    for i in range(0, len(J), chunk):
        b = J[i:i + chunk]; m = len(b); b = b + [b[-1]] * (chunk - m)
        r = f(jax.vmap(jax.random.PRNGKey)(jnp.array([x[1] for x in b])), jnp.array([params[x[0]] for x in b], jnp.float32), scale)
        out.append([np.asarray(x)[:m] for x in jax.device_get(r)])
    o = [np.concatenate([x[j] for x in out]) for j in range(5)]
    k = len(seeds)
    return [summarise(*[x[i * k:(i + 1) * k] for x in o]) for i in range(len(params))]


F = [(c, l, h, ox, oy) for c in (50, 65, 80, 100, 130) for l in (0.10, 0.17, 0.24) for h in (0.42, 0.5, 0.58)
     for ox, oy in ((0, 0), (13, 13), (-13, -13))]
X = [(m, g, 0, 0, 0) for m in (0, 1, 2, 4, 7, 11, 16) for g in (0, 10, 20)]
res = {}
for scale, ntest in ((0.6, 16), (0.72, 8)):
    for nm, kind, grid in (("fixed", fixed, F), ("maxp", maxp, X)):
        t0 = time.time(); f = episode(kind)
        a = run(f, grid, range(9000, 9002), scale); order = np.argsort([x["mean_delay_s"]["mean"] for x in a])
        top = [grid[i] for i in order[:8]]
        b = run(f, top, range(9002, 9010), scale); j = int(np.argmin([x["mean_delay_s"]["mean"] for x in b]))
        test = run(f, [top[j]], range(10000, 10000 + ntest), scale)[0]
        res[f"{nm}_tuned@{scale}"] = dict(params=top[j], tried=len(grid), tune_delay=b[j]["mean_delay_s"]["mean"], **test)
        print(nm, scale, top[j], {k: round(v["mean"], 1) for k, v in test.items()}, f"{(time.time() - t0) / 60:.1f} min", flush=True)
        json.dump(res, open("results/baselines_tuned.json", "w"), indent=1)
print("TUNE DONE")
