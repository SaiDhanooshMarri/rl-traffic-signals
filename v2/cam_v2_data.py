"""Scene collector for the v2 camera detector.

Runs the traffic simulator under max-pressure control and stores the vehicle states in front of every approach
camera (not the images), so any number of differently lit crops can be rendered later without re-simulating.
Splits use disjoint simulator seeds: train 1000+, val 5000+ (thresholds and model selection), test 9000+ (final numbers only).

Usage: python cam_v2_data.py --split train --episodes 12
"""
import argparse, os, time
import jax, jax.numpy as jnp
import numpy as np
import net, sim, controllers as C, camera as cam

BASE = dict(train=1000, val=5000, test=9000)
WARM, EVERY, SNAPS = 150, 5, 110            # decisions (5 s each): snapshots every 25 s from minute 12.5 on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(BASE), required=True); ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--out", default="runs/cam_v2/scenes"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = cam.add_static(C.add_static(sim.Static(net.build())))
    lanes = st.app_lanes.reshape(-1, 3)
    has = np.asarray((lanes < st.NL).any(-1))

    @jax.jit
    def warm(key, scale):
        s = sim.reset(st, key, scale)
        return jax.lax.fori_loop(0, WARM, lambda i, x: sim.decision(st, x, C.max_pressure(st, x)), s)

    @jax.jit
    def snap(s):
        s = jax.lax.fori_loop(0, EVERY - 1, lambda i, x: sim.decision(st, x, C.max_pressure(st, x)), s)
        s = sim.set_phase(st, s, C.max_pressure(st, s))
        sp = jax.lax.fori_loop(0, sim.DEC - 1, lambda i, x: sim.step(st, x), s)
        s = sim.step(st, sp)
        f = jax.vmap(lambda ln, x: cam.approach_vehicles(st, x, ln), (0, None))
        return s, f(lanes, sp), f(lanes, s)

    for e in range(a.episodes):
        seed = BASE[a.split] + e; fn = os.path.join(a.out, f"{a.split}_{seed}.npz")
        if os.path.exists(fn):
            continue
        t0 = time.time(); k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
        s = warm(k1, jax.random.uniform(k2, minval=0.4, maxval=0.8)); rows = {}
        for j in range(SNAPS):
            s, v1, v2 = snap(s)
            for tag, v in (("a", v1), ("b", v2)):
                for q, x in v.items():
                    x = np.asarray(x)[has]
                    rows.setdefault(f"{tag}_{q}", []).append(x.astype(np.float32) if x.dtype.kind == "f" else x)
            rows.setdefault("t", []).append(np.full(has.sum(), int(s.t)))
        d = {q: np.concatenate(x) for q, x in rows.items()}
        np.savez_compressed(fn + ".tmp.npz", **d); os.replace(fn + ".tmp.npz", fn)
        amb = d["b_valid"] & (d["b_cls"] == 3) & (d["b_d"] >= 0) & (d["b_d"] < 57.6)
        print(f"{fn}: {len(d['t'])} crops, {amb.sum()} ambulance sightings, {len(np.unique(d['b_vid'][amb]))} distinct, {time.time()-t0:.0f}s", flush=True)
    print("RESULT collected", a.split)


if __name__ == "__main__":
    main()
