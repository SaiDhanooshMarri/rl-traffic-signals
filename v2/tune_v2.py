"""Second tuning pass for the baselines and the ambulance corridor. Every choice is made on seeds 9000-9999.

  * fixed-time: wider grid than tune_baselines.py, whose best cycle and offsets sat on the edge of its grid.
  * max-pressure: finer grid around the first optimum.
  * corridor look-ahead and queue-flush allowance (seconds): the lowest ambulance delay among settings that raise everybody's mean delay by at most
    5 % (averaged over both demand levels); if none does, the setting with the smallest rise. Chosen with true positions
    and then used unchanged for the camera-triggered version.

  python tune_v2.py   -> results/tuned_v2.json   (resumable per block)
Concepts used: classic fixed-time coordination (cycle, split, offset); max-pressure control with minimum green.
"""
import argparse, itertools, json, os, time
import jax, jax.numpy as jnp, numpy as np
import controllers as C, sim
import evaluate as E

OUT = "results/tuned_v2.json"
F = [(c, l, h, o, o) for c in (100, 130, 160, 190, 230, 280) for l in (0.10, 0.14, 0.17, 0.21) for h in (0.42, 0.5, 0.58)
     for o in (-39, -26, -13, 0, 13)]
X = [(m, g, 0, 0, 0) for m in (0, 0.5, 1, 2) for g in (0, 5, 10, 15, 20)]
HZ = [(h, f) for h in (10.0, 15.0, 20.0, 27.0, 35.0) for f in (0.0, 15.0, 30.0, 1000.0)]       # look-ahead, longest queue-flush allowance


def main():
    a = argparse.Namespace(ppo="runs/ppo/ckpt.pkl", det="runs/cam_v2/det_drop_in.pkl", pred="runs/pred/pred.pkl")
    n, st, M = E.setup(a); T = sim.EP_LEN // sim.DEC
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    save = lambda: json.dump(res, open(OUT, "w"), indent=1)

    def runner(kind):
        def one(key, p, scale):
            return E.make_episode(st, {**M, "tuned": {kind: p}}, kind + "_t", T)(key, scale)[:5]
        return jax.jit(jax.vmap(one, in_axes=(0, 0, None)))

    def run(f, params, seeds, scale, chunk=32):
        J = list(itertools.product(range(len(params)), seeds)); out = []
        for i in range(0, len(J), chunk):
            b = J[i:i + chunk]; m = len(b); b = b + [b[-1]] * (chunk - m)
            r = f(jax.vmap(jax.random.PRNGKey)(jnp.array([x[1] for x in b])), jnp.array([params[x[0]] for x in b], jnp.float32), scale)
            out.append([np.asarray(x)[:m] for x in jax.device_get(r)])
        o = [np.concatenate([x[j] for x in out]) for j in range(5)]; k = len(seeds)
        return [E.summarise(*[x[i * k:(i + 1) * k] for x in o])["mean_delay_s"]["mean"] for i in range(len(params))]

    for kind, grid in (("maxp", X), ("fixed", F)):
        f = None
        for scale in (0.6, 0.72):
            if f"{kind}@{scale}" in res:
                continue
            f = f or runner(kind); t0 = time.time()
            r1 = run(f, grid, range(9000, 9002), scale); top = [grid[i] for i in np.argsort(r1)[:8]]
            r2 = run(f, top, range(9002, 9010), scale); j = int(np.argmin(r2))
            res[f"{kind}@{scale}"] = dict(params=top[j], tried=len(grid), tune_delay=r2[j], runners_up=[[list(p), round(x, 1)] for p, x in zip(top, r2)])
            print(kind, scale, top[j], round(r2[j], 1), round((time.time() - t0) / 60, 1), "min", flush=True); save()
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(9010, 9018))
    for tag, base in (("maxp", "maxp_t"), ("rl", "rl_gt")):
        if "horizon:" + tag in res:
            continue
        rows = {}
        for hz in [(0.0, 0.0)] + HZ:
            d, am = [], []
            for scale in (0.6, 0.72):
                M["tuned"] = {k: jnp.array(res[f"{k}@{scale}"]["params"], jnp.float32) for k in ("fixed", "maxp")}
                f = jax.jit(jax.vmap(E.make_episode(st, M, base + ("+true" if hz[0] else ""), T, horizon=hz), in_axes=(0, None)))
                r = E.summarise(*[np.asarray(x) for x in jax.device_get(f(keys, scale)[:5])])
                d.append(r["mean_delay_s"]["mean"]); am.append(r["amb_delay_s"]["mean"])
            rows[hz] = (d, am); print(tag, "corridor", hz, "delay", np.round(d, 1), "ambulance", np.round(am, 1), flush=True)
        rise = {h: float(np.mean(np.array(rows[h][0]) / np.array(rows[(0.0, 0.0)][0])) - 1) for h in HZ}
        ok = [h for h in HZ if rise[h] <= 0.05]
        best = min(ok, key=lambda h: np.mean(rows[h][1])) if ok else min(HZ, key=lambda h: rise[h])
        res["horizon:" + tag] = dict(horizon=list(best), within_5pct=bool(ok), rise={str(h): v for h, v in rise.items()}, table={str(h): rows[h] for h in rows}); save()
        print(tag, "chosen corridor", best, flush=True)
    print("TUNE DONE", flush=True)


if __name__ == "__main__":
    main()
