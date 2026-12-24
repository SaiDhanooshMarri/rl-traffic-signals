"""Where is traffic heading? A learned short-term predictor per intersection, and an MPC controller that uses it.

Predicts, from the last three observations (15 s of camera features) and a learned intersection embedding:
  * camera lane features (count, halted, moving, occupancy) 30 s and 60 s ahead (queue forecast),
  * turning shares (left / through / right) of the vehicles each approach will discharge in the next 60 s,
  * inflow on each approach over the next 60 s.

Concepts used: data-driven short-term traffic forecasting with neural networks; turning-ratio (OD) estimation
from movement counts; receding-horizon model-predictive control over a point-queue (store-and-forward) model.

Usage: python predictor.py train --out runs/pred ; python predictor.py eval --out runs/pred
"""
import argparse, os, pickle, json, time
import jax, jax.numpy as jnp
import numpy as np
import flax.linen as nn
import optax
import net, sim, controllers as C

HIST = 3
H30, H60 = 6, 12


class Predictor(nn.Module):
    @nn.compact
    def __call__(self, oh, sid):
        """oh [..., S, HIST*D] stacked observations, sid [S] node ids."""
        e = nn.Embed(64, 16)(sid)
        e = jnp.broadcast_to(e, oh.shape[:-1] + (16,))
        x = jnp.concatenate([oh, e], -1)
        x = nn.relu(nn.Dense(256)(x)); x = nn.relu(nn.Dense(256)(x)); x = nn.relu(nn.Dense(128)(x))
        return dict(f30=nn.Dense(48)(x), f60=nn.Dense(48)(x), share=nn.Dense(12)(x).reshape(x.shape[:-1] + (4, 3)),
                    inflow=nn.softplus(nn.Dense(4)(x)))


def collect(st, key, E=32, scale_rng=(0.45, 0.75)):
    """One episode per env under a random mix of controllers; returns per-decision arrays."""
    k1, k2, k3 = jax.random.split(key, 3)
    scales = jax.random.uniform(k1, (E,), minval=scale_rng[0], maxval=scale_rng[1])
    which = jax.random.randint(k2, (E,), 0, 3)
    T = sim.EP_LEN // sim.DEC

    def one(kk, sc, w):
        s = sim.reset(st, kk, sc)
        def body(s, _):
            a = jnp.select([w == 0, w == 1], [C.max_pressure(st, s), C.fixed_time(st, s)], C.max_pressure(st, s, margin=6.0))
            ov, m, _ = C.corridor_plan(st, s)
            s = sim.decision(st, s, jnp.where(m, ov, a))
            inflow = jnp.where(st.sig_in >= 0, s.lin[jnp.maximum(st.sig_in, 0)], 0.0)
            return s, (sim.obs(st, s), s.crossed, inflow)
        _, out = jax.lax.scan(body, s, None, length=T)
        return out
    return jax.vmap(one)(jax.random.split(k3, E), scales, which)   # each [E,T,S,...]


def targets(o, cr, inf):
    """Build inputs/targets for every usable time index. o [E,T,S,D]."""
    T = o.shape[1]
    ts = np.arange(HIST - 1, T - H60)
    oh = jnp.concatenate([o[:, ts - k] for k in range(HIST)], -1)                 # [E,N,S,HIST*D]
    f30 = o[:, ts + H30, :, :48]; f60 = o[:, ts + H60, :, :48]
    cs = jnp.cumsum(cr, 1); ci = jnp.cumsum(inf, 1)
    share_cnt = cs[:, ts + H60] - cs[:, ts]                                       # [E,N,S,4,3]
    infl = ci[:, ts + H60] - ci[:, ts]                                            # [E,N,S,4]
    past_in = ci[:, ts] - ci[:, np.maximum(ts - H60, 0)]
    return oh, f30, f60, share_cnt, infl, o[:, ts, :, :48], past_in


def loss_fn(p, model, sid, oh, f30, f60, sc, inf):
    y = model.apply(p, oh, sid)
    l1 = ((y["f30"] - f30) ** 2).mean() + ((y["f60"] - f60) ** 2).mean()
    tot = sc.sum(-1, keepdims=True)
    l2 = -(sc * jax.nn.log_softmax(y["share"], -1)).sum() / jnp.maximum(tot.sum(), 1.0)
    l3 = ((y["inflow"] - inf) ** 2).mean() / 25.0
    return 10 * l1 + l2 + l3


def predict_fn(model):
    sid = jnp.arange(64)
    def f(params, ohist):
        y = model.apply(params, ohist, sid)
        y["share"] = jax.nn.softmax(y["share"], -1)
        return y
    return f


# ---------------------------------------------------------------- MPC using the predictor
SEQ = jnp.array([(a, b) for a in range(4) for b in range(4)])


def mpc_act(st, o, y, phase, step_s=10.0, sat=0.5):
    """o [S,D] current observation, y predictor output (one env). Point-queue rollout over 2 x step_s."""
    lf = o[:, :48].reshape(-1, 4, 3, 4)
    q = lf[..., 3] * st.K                                       # vehicles on each approach lane
    share = y["share"]                                          # [S,4,3] L/T/R
    lam_app = y["inflow"] / 60.0                                # veh/s per approach
    act = st.link_lane_active[jnp.maximum(st.sig_in, 0)] & (st.sig_in >= 0)[..., None]   # [S,4,3]
    nthru = jnp.maximum(act[..., 1:].sum(-1), 1)
    lam = jnp.stack([lam_app * share[..., 0], lam_app * (share[..., 1] + share[..., 2]) / nthru,
                     lam_app * (share[..., 1] + share[..., 2]) / nthru], -1) * act
    need = st.L_need[st.app_lanes]                               # [S,4,3]
    dn = o[:, 48:52]
    a = jnp.arange(4)[:, None]; l = jnp.arange(3)[None, :]
    side = jnp.where(l == 0, (a + 1) % 4, (a + 2) % 4)
    room = 1.0 - dn[:, side] ** 2                                # downstream blocking factor [S,4,3]

    def cost(seq):
        qq, c, prev = q, 0.0, phase
        for p in (seq[0], seq[1]):
            sw = (p != prev)
            g = jnp.maximum(step_s - 3.0 * sw, 0.0)[:, None, None]
            serve = jnp.where(need == p, jnp.minimum(qq + lam * step_s, sat * g * room), 0.0)
            q2 = jnp.maximum(qq + lam * step_s - serve, 0.0) * act
            c = c + 0.5 * (qq + q2).sum((1, 2)) * step_s + 2.0 * sw
            qq, prev = q2, jnp.full_like(phase, p)
        return c
    costs = jax.vmap(cost)(SEQ)                                   # [16,S]
    return SEQ[jnp.argmin(costs, 0), 0].astype(jnp.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"]); ap.add_argument("--out", default="runs/pred")
    ap.add_argument("--episodes", type=int, default=4); ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    n = net.build(); st = C.add_static(sim.Static(n))
    model = Predictor(); sid = jnp.arange(64)
    col = jax.jit(lambda k: collect(st, k))
    tg = jax.jit(targets); colE = jax.jit(lambda k: collect(st, k, E=12))
    ck = os.path.join(a.out, "pred.pkl")
    if a.mode == "eval":
        p = pickle.load(open(ck, "rb"))["params"]
        res = []
        for i in range(2):
            oh, f30, f60, sc, inf, now, past_in = tg(*colE(jax.random.PRNGKey(20000 + i)))
            y = jax.jit(lambda oh: model.apply(p, oh, sid))(oh)
            def cnt_err(pred, tgt):   # MAE on halted vehicles per lane (queue) in vehicles
                return float(jnp.abs((pred[..., 1::4] - tgt[..., 1::4]) * 10).mean())
            tot = sc.sum(-1, keepdims=True); m = (tot[..., 0] >= 3)
            emp = sc / jnp.maximum(tot, 1)
            prior = (sc.sum((0, 1, 2)) / sc.sum((0, 1, 2)).sum(-1, keepdims=True))
            ps = jax.nn.softmax(y["share"], -1)
            res.append(dict(queue60_mae_learned=cnt_err(y["f60"], f60), queue60_mae_persistence=cnt_err(now, f60),
                            queue30_mae_learned=cnt_err(y["f30"], f30), queue30_mae_persistence=cnt_err(now, f30),
                            turn_share_L1_learned=float((jnp.abs(ps - emp).sum(-1) * m).sum() / m.sum()),
                            turn_share_L1_prior=float((jnp.abs(prior - emp).sum(-1) * m).sum() / m.sum()),
                            inflow60_mae_learned=float(jnp.abs(y["inflow"] - inf).mean()),
                            inflow60_mae_persistence=float(jnp.abs(past_in - inf).mean())))
        r = {k: float(np.mean([x[k] for x in res])) for k in res[0]}
        json.dump(r, open(os.path.join(a.out, "predictor_eval.json"), "w"), indent=1)
        print("RESULT predictor", json.dumps(r)); return
    t0 = time.time()
    O, CS, CI = [], [], []
    for e in range(a.episodes):
        o, cr, inf = col(jax.random.PRNGKey(e))
        O.append(o.astype(jnp.float16)); CS.append(jnp.cumsum(cr, 1)); CI.append(jnp.cumsum(inf, 1))
        print("collected episode batch", e, round((time.time() - t0) / 60, 1), "min", flush=True)
    O = jnp.concatenate(O); CS = jnp.concatenate(CS); CI = jnp.concatenate(CI)
    NE, T = O.shape[0], O.shape[1]

    def batch(k, B=256):
        k1, k2 = jax.random.split(k)
        e = jax.random.randint(k1, (B,), 0, NE); t = jax.random.randint(k2, (B,), HIST - 1, T - H60)
        oh = jnp.concatenate([O[e, t - j] for j in range(HIST)], -1).astype(jnp.float32)
        return (oh, O[e, t + H30, :, :48].astype(jnp.float32), O[e, t + H60, :, :48].astype(jnp.float32),
                CS[e, t + H60] - CS[e, t], CI[e, t + H60] - CI[e, t])
    params = model.init(jax.random.PRNGKey(0), batch(jax.random.PRNGKey(0), 2)[0], sid)
    tx = optax.adam(optax.cosine_decay_schedule(1e-3, a.steps, 0.05)); opt = tx.init(params)

    @jax.jit
    def upd(params, opt, k):
        l, g = jax.value_and_grad(loss_fn)(params, model, sid, *batch(k))
        u, opt = tx.update(g, opt, params)
        return optax.apply_updates(params, u), opt, l
    key = jax.random.PRNGKey(1)
    for i in range(a.steps):
        key, k = jax.random.split(key)
        params, opt, l = upd(params, opt, k)
        if i % 500 == 0:
            print(json.dumps(dict(step=i, loss=float(l), min=round((time.time() - t0) / 60, 1))), flush=True)
    pickle.dump(dict(params=jax.device_get(params)), open(ck, "wb"))
    print("RESULT predictor trained", a.steps, "steps on", NE, "episodes")


if __name__ == "__main__":
    main()
