"""Held-out evaluation of every controller, plus episode recordings for the video.

Controller names are a base plus an optional ambulance corridor:
  fixed_t, maxp_t  fixed-time and max-pressure with the settings tuned on seeds 9000+ (tune_v2.py); fixed, maxp = untuned
  mpc              receding-horizon planner on the learned predictor
  rl_gt, rl_det    learned policy on true lane counts / on counts from the camera detector
  +true            corridor (and the policy's ambulance input) from the simulator's exact ambulance positions
  +cam             both from the camera tracker in ambulance.py; the route comes from dispatch
rl_det on its own already takes its ambulance input from the camera tracker, so no true position reaches it.
The occupancy of whole links stays a loop-detector value in every version.

Usage: python evaluate.py --seeds 16 --scale 0.6 --tag _final06 ; python evaluate.py --seeds 0 --record rl_det+cam,maxp_t,fixed_t
Writes results/eval_v2<tag>.json (per-seed values included) and runs/rec_<name>.npz.
"""
import argparse, os, pickle, json, time
import jax, jax.numpy as jnp
import numpy as np
import net, sim, controllers as C, camera as cam, predictor as P, ambulance as A
from ppo import Policy

HIST = P.HIST
NSNAP = 1800
AMB0 = 48 + 4 + 4 + 2          # first column of the policy's ambulance input in sim.obs


def setup(a):
    n = net.build(); st = cam.add_static(C.add_static(sim.Static(n)))
    # rank of each approach lane slot as seen by the camera (2-lane roads: slot0->0, slot2->1)
    nl = np.where(n.sig_in >= 0, n.lnl[np.maximum(n.sig_in, 0)], 2)
    r = np.stack([np.zeros_like(nl), np.where(nl == 3, 1, -1), np.where(nl == 3, 2, 1)], -1)
    st.rank_of_slot = jnp.array(r)
    M = {}
    if os.path.exists(a.ppo):
        M["pol"] = pickle.load(open(a.ppo, "rb"))["params"]
    if os.path.exists(a.det):
        M["det"] = pickle.load(open(a.det, "rb"))["params"]
    if os.path.exists(a.pred):
        M["pred"] = pickle.load(open(a.pred, "rb"))["params"]
    return n, st, M


def decision_pair(st, s, act):
    s = sim.set_phase(st, s, act)
    s = s._replace(lin=jnp.zeros_like(s.lin), crossed=jnp.zeros_like(s.crossed))
    s = jax.lax.fori_loop(0, sim.DEC - 1, lambda i, x: sim.step(st, x), s)
    return s, sim.step(st, s)


def make_episode(st, M, name, T, record=False, horizon=(35.0, 1e3)):
    pol, det, pmod = Policy(), cam.Detector(), P.Predictor()
    pred = P.predict_fn(pmod)
    base, _, src = name.partition("+")
    assert src in ("", "true", "cam"), name
    use_det = base == "rl_det"
    track = src == "cam" or (use_det and src != "true")
    tuned = M.get("tuned", {})
    lanes_all = st.app_lanes.reshape(-1, 3)

    def det_all(sp, s, k):
        keys = jax.random.split(k, lanes_all.shape[0])
        def f(args):
            ln, kk = args
            x, _, _ = cam.camera_pair(st, sp, s, ln, kk)
            return det.apply(M["det"], x[None])[0]
        return jax.lax.map(f, (lanes_all, keys), batch_size=64)            # [S*4,3,12,6]

    def det_obs(sp, s, k):
        feats = cam.det_lane_feats(det_all(sp, s, k), jnp.ones(3)).reshape(st.S, 4, 3, 3)
        rk = st.rank_of_slot
        g = jnp.take_along_axis(feats, jnp.maximum(rk, 0)[..., None], 2) * (rk >= 0)[..., None]
        occ = (s.cnt / st.K)[st.app_lanes]
        return jnp.concatenate([g, occ[..., None]], -1)

    def one(key, scale):
        s = sim.reset(st, key, scale)
        hist = jnp.zeros((HIST, st.S, sim.OBS_DIM))

        def body(carry, _):
            s, sp, hist, k, age, tr = carry
            k, kd, kt = jax.random.split(k, 3)
            o = sim.obs(st, s, det_obs(sp, s, kd)) if use_det else sim.obs(st, s)
            est = None
            if track:
                tr = A.dispatch(st, s, tr); est = A.estimate(st, tr)
                o = o.at[:, AMB0:AMB0 + 4].set(A.policy_feature(st, est))
            hist = jnp.concatenate([o[None], hist[:-1]], 0)
            oh = jnp.concatenate([hist[j] for j in range(HIST)], -1)
            y = pred(M["pred"], oh) if "pred" in M and (base == "mpc" or record) else None
            if base == "fixed":
                act = C.fixed_time(st, s)
            elif base == "maxp":
                act = C.max_pressure(st, s)
            elif base == "fixed_t":
                act = C.fixed_plan(st, s, tuned["fixed"])
            elif base == "maxp_t":
                act = C.max_pressure_hold(st, s, tuned["maxp"], age)
            elif base == "mpc":
                act = P.mpc_act(st, o, y, s.phase)
            else:
                logits, _ = pol.apply(M["pol"], o, st.nbr)
                act = jnp.argmax(logits, -1).astype(jnp.int32)
            plan = jnp.full((C.N_AMB, C.HOPS, 3), -1.0)
            if src:
                ov, m, plan = C.corridor_plan(st, s, horizon[0], est, horizon[1])
                act = jnp.where(m, ov, act)
            age = jnp.where(act != s.phase, 0.0, age + sim.DEC)
            s1 = sim.set_phase(st, s, act)
            s1 = s1._replace(lin=jnp.zeros_like(s1.lin), crossed=jnp.zeros_like(s1.crossed))

            def second(c, k_):
                x, _, tr = c
                x2 = sim.step(st, x); out = None
                if track:
                    tr = A.truth_error(st, x2, A.look(st, det, M["det"], x, x2, tr, k_))
                if record:
                    valid = (jnp.arange(st.K)[None, :] < x2.cnt[:, None]).at[st.NL].set(False).reshape(-1)
                    idx = jnp.nonzero(valid, size=NSNAP, fill_value=-1)[0]
                    ln = jnp.where(idx >= 0, idx // st.K, st.NL); sl = jnp.where(idx >= 0, idx % st.K, 0)
                    out = dict(lane=ln.astype(jnp.int16), pos=x2.pos[ln, sl].astype(jnp.float32),
                               cls=x2.cls[ln, sl].astype(jnp.int8), vid=x2.vid[ln, sl], vel=x2.vel[ln, sl].astype(jnp.float16),
                               phase=x2.phase.astype(jnp.int8), yel=x2.yel.astype(jnp.int8))
                    if use_det:      # every camera, every second (boxes in the video)
                        d = det_all(x, x2, jax.random.fold_in(k_, 5))
                        out["det"] = (jnp.argmax(d[..., :5], -1) + 8 * (d[..., 5] > 0)).astype(jnp.int8).reshape(st.S, 4, 3, cam.NCELL)
                    if track:
                        ok, link, rem, _, _ = A.estimate(st, tr)
                        out.update(trk_ok=ok, trk_link=link.astype(jnp.int16), trk_rem=rem, trk_vid=tr["vid"], trk_hit=tr["hit"])
                return (x2, x, tr), out
            (s2, sp2, tr), snaps = jax.lax.scan(second, (s1, s1, tr), jax.random.split(kt, sim.DEC))
            rec = None
            if record:
                rec = dict(snaps=snaps, phase=s.phase.astype(jnp.int8), yel=s.yel.astype(jnp.int8), act=act.astype(jnp.int8),
                           cnt=s.cnt[:-1].astype(jnp.int8), plan=plan, t=s.t,
                           inc=jnp.stack([s.inc_lane.astype(jnp.float32), s.inc_t0, s.inc_t1]), stats=s2.stats, backlog=s2.backlog.sum(),
                           halted=((jnp.arange(st.K)[None, :] < s.cnt[:, None]) & (s.vel < 1.0)).sum(1)[:-1].astype(jnp.int8))
                if y is not None:
                    rec.update(share=y["share"].astype(jnp.float16), inflow=y["inflow"].astype(jnp.float16))
            return (s2, sp2, hist, k, age, tr), rec
        c0 = (s, s, hist, jax.random.fold_in(key, 99), jnp.full(st.S, 99.0), A.init(st))
        (s, _, _, _, _, tr), rec = jax.lax.scan(body, c0, None, length=T)
        valid = jnp.arange(st.K)[None, :] < s.cnt[:, None]
        amb_in = (valid & (s.cls == 3)).sum(); amb_in_d = jnp.where(valid & (s.cls == 3), s.dly, 0).sum()
        return s.stats, amb_in, amb_in_d, s.cnt[:-1].sum(), s.backlog.sum(), tr["m"], rec
    return one


def per_seed(stats, amb_in, amb_in_d, in_net, backlog):
    S = {k: stats[:, i] for i, k in enumerate(sim.STAT_NAMES)}
    veh = S["spawned"] + S["amb_spawned"] + backlog
    hrs = sim.EP_LEN / 3600
    return dict(mean_delay_s=(S["delay"] + S["backlog_delay"]) / veh, stops_per_veh=S["stops"] / veh,
                throughput_veh_h=S["exits"] / hrs, spillback_lane_min=S["spill"] / 60.0,
                amb_delay_s=(S["amb_delay"] + amb_in_d) / np.maximum(S["amb_exits"] + amb_in, 1),
                amb_completed=S["amb_exits"] / np.maximum(S["amb_spawned"], 1), vehicles=veh)


def summarise(*a):
    return {k: dict(mean=float(np.mean(v)), std=float(np.std(v))) for k, v in per_seed(*a).items()}


def tracking(m):
    """Pooled tracker quality over all seeds (see ambulance.init for the columns)."""
    m = np.asarray(m).sum(0)
    return dict(dispatched=int(m[6]), found=int(m[4]), wait_for_first_fix_s=float(m[5] / max(m[4], 1)), time_tracked=float(m[1] / max(m[0], 1)),
                mean_error_m=float(m[2] / max(m[1], 1)), share_error_over_60m=float(m[3] / max(m[1], 1)), dropped=int(m[7]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16); ap.add_argument("--scale", type=float, default=0.6)
    ap.add_argument("--seed0", type=int, default=10000)
    ap.add_argument("--ppo", default="runs/ppo/ckpt.pkl"); ap.add_argument("--det", default="runs/cam_v2/det_drop_in.pkl")
    ap.add_argument("--pred", default="runs/pred/pred.pkl"); ap.add_argument("--tuned", default="results/tuned_v2.json")
    ap.add_argument("--only", default="fixed_t,maxp_t,maxp_t+true,maxp_t+cam,mpc,rl_gt,rl_gt+true,rl_det,rl_det+true,rl_det+cam")
    ap.add_argument("--record", default=""); ap.add_argument("--rec_seed", type=int, default=10000); ap.add_argument("--tag", default="")
    ap.add_argument("--chunk", type=int, default=8); ap.add_argument("--det_chunk", type=int, default=4); ap.add_argument("--T", type=int, default=sim.EP_LEN // sim.DEC)
    a = ap.parse_args()
    n, st, M = setup(a); T = a.T; hz = {}
    if os.path.exists(a.tuned):
        t = json.load(open(a.tuned))
        M["tuned"] = {k: jnp.array(t[f"{k}@{a.scale}"]["params"], jnp.float32) for k in ("fixed", "maxp") if f"{k}@{a.scale}" in t}
        hz = {k[8:]: v["horizon"] for k, v in t.items() if k.startswith("horizon:")}
    horizon = lambda nm: hz.get("maxp" if nm.startswith("maxp") else "rl", (35.0, 1e3))
    os.makedirs("results", exist_ok=True); os.makedirs("runs", exist_ok=True)
    outp = f"results/eval_v2{a.tag}.json"
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(a.seed0, a.seed0 + a.seeds))
    for nm in [x for x in a.only.split(",") if x] if a.seeds else []:
        if nm in res:
            continue
        t0 = time.time()
        f = jax.jit(jax.vmap(make_episode(st, M, nm, T, horizon=horizon(nm)), in_axes=(0, None)))
        chunk = a.det_chunk if "det" in nm else a.chunk
        outs = [jax.device_get(f(keys[i:i + chunk], a.scale)[:6]) for i in range(0, a.seeds, chunk)]
        outs = [np.concatenate([o[j] for o in outs]) for j in range(6)]
        res[nm] = summarise(*outs[:5])
        res[nm]["per_seed"] = {k: np.round(np.asarray(v, float), 4).tolist() for k, v in per_seed(*outs[:5]).items()}
        if "+" in nm: res[nm]["horizon"] = horizon(nm)
        if outs[5].sum() > 0: res[nm]["tracking"] = tracking(outs[5])
        res[nm]["minutes"] = round((time.time() - t0) / 60, 1)
        print(nm, json.dumps({k: round(v["mean"], 2) for k, v in res[nm].items() if isinstance(v, dict) and "mean" in v}), res[nm].get("tracking", ""), res[nm]["minutes"], "min", flush=True)
        json.dump(res, open(outp, "w"), indent=1)
    if a.seeds: print("RESULT eval written", outp)
    for nm in [x for x in a.record.split(",") if x]:
        t0 = time.time()
        f = jax.jit(make_episode(st, M, nm, T, record=True, horizon=horizon(nm)))
        rec = jax.device_get(f(jax.random.PRNGKey(a.rec_seed), a.scale))[6]
        flat = {}
        for k, v in rec.items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    flat[f"{k}_{k2}"] = np.asarray(v2)
            else:
                flat[k] = np.asarray(v)
        np.savez_compressed(f"runs/rec_{nm.replace('+', '_')}{a.tag}.npz", **flat)
        print("RESULT recorded", nm, round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
