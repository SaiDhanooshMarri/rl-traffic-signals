"""Shared graph-attention policy for all 64 signals, trained on GPU: behaviour cloning from max-pressure,
then PPO with thousands of intersections in parallel.

Concepts used: Proximal Policy Optimization with clipped objective and GAE (Schulman et al., 2017 / 2016);
parameter sharing across agents; single-head dot-product attention over graph neighbours (as in graph
attention networks); behaviour cloning warm start; observation-noise augmentation for perception robustness.

Usage: python ppo.py --out runs/ppo --updates 2500 [--envs 128]
Restartable: resumes from <out>/ckpt.pkl.
"""
import argparse, os, pickle, time, json
import jax, jax.numpy as jnp
import numpy as np
import flax.linen as nn
import optax
import net, sim, controllers as C

T_ROLL = 32


class Policy(nn.Module):
    hid: int = 128

    @nn.compact
    def __call__(self, o, nbr):
        """o [..., S, D], nbr [S, 4] (-1 = none). Returns logits [..., S, 4], value [..., S]."""
        h = nn.relu(nn.Dense(self.hid)(o)); h = nn.relu(nn.Dense(self.hid)(h))
        S = o.shape[-2]
        idx = jnp.concatenate([jnp.arange(S)[:, None], jnp.maximum(nbr, 0)], 1)   # [S,5]
        msk = jnp.concatenate([jnp.ones((S, 1), bool), nbr >= 0], 1)
        hn = h[..., idx, :]                                                      # [...,S,5,H]
        dirs = nn.Embed(5, self.hid)(jnp.arange(5))                              # which neighbour slot
        hn = hn + dirs
        q = nn.Dense(64)(h); k = nn.Dense(64)(hn); v = nn.Dense(self.hid)(hn)
        att = jnp.einsum("...sd,...snd->...sn", q, k) / 8.0
        att = jnp.where(msk, att, -1e9); w = jax.nn.softmax(att, -1)
        ctx = jnp.einsum("...sn,...snd->...sd", w, v)
        z = nn.relu(nn.Dense(self.hid)(jnp.concatenate([h, ctx], -1)))
        logits = nn.Dense(4, kernel_init=nn.initializers.orthogonal(0.01))(z)
        val = nn.Dense(1)(nn.relu(nn.Dense(self.hid)(z)))[..., 0]
        return logits, val


def noisy(key, o, sigma):
    """Perception-noise augmentation on the camera count features (count, halted, moving)."""
    S = o.shape[-2]
    lf = o[..., :48].reshape(o.shape[:-1] + (12, 4))
    nz = sigma * jax.random.normal(key, lf.shape[:-1] + (3,))
    lf = lf.at[..., :3].set(jnp.maximum(lf[..., :3] + nz, 0.0))
    return jnp.concatenate([lf.reshape(o.shape[:-1] + (48,)), o[..., 48:]], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/ppo"); ap.add_argument("--updates", type=int, default=2500)
    ap.add_argument("--envs", type=int, default=128); ap.add_argument("--bc", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--noise", type=float, default=0.08)
    ap.add_argument("--max_min", type=float, default=280.0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n = net.build(); st = C.add_static(sim.Static(n))
    pol = Policy(); E = a.envs; S = st.S
    key = jax.random.PRNGKey(a.seed)
    params = pol.init(key, jnp.zeros((S, sim.OBS_DIM)), st.nbr)
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(a.lr))
    opt = tx.init(params)
    ck = os.path.join(a.out, "ckpt.pkl"); upd0 = 0; log = []
    if os.path.exists(ck):
        d = pickle.load(open(ck, "rb")); params, opt, upd0, log = d["params"], d["opt"], d["update"], d["log"]
        print("resumed at update", upd0)

    def reset_all(k):
        ks = jax.random.split(k, E + 1)
        scales = jax.random.uniform(ks[0], (E,), minval=0.45, maxval=0.75)
        return jax.vmap(lambda kk, sc: sim.reset(st, kk, sc))(ks[1:], scales)

    obs_f = jax.vmap(lambda s: sim.obs(st, s))
    rew_f = jax.vmap(lambda s: sim.local_reward(st, s))
    nbr = st.nbr; nb_ok = (nbr >= 0)

    def shaped(r):     # own reward + half the neighbours' mean (encourages cooperation)
        rn = jnp.where(nb_ok, r[..., jnp.maximum(nbr, 0)], 0.0).sum(-1) / nb_ok.sum(-1)
        return 0.2 * (r + 0.5 * rn)

    @jax.jit
    def rollout(params, s, k, teacher):
        def body(carry, _):
            s, k = carry
            k, k1, k2 = jax.random.split(k, 3)
            o = obs_f(s)
            on = noisy(k2, o, a.noise)
            logits, val = pol.apply(params, on, nbr)
            act = jax.random.categorical(k1, logits)
            mp = jax.vmap(lambda x: C.max_pressure(st, x))(s)
            act = jnp.where(teacher, mp, act)
            lp = jnp.take_along_axis(jax.nn.log_softmax(logits), act[..., None], -1)[..., 0]
            s2 = jax.vmap(lambda x, u: sim.decision(st, x, u))(s, act)
            r = shaped(rew_f(s2))
            done = s2.t >= sim.EP_LEN
            return (s2, k), (on, act, lp, val, r, done, mp)
        (s, k), tr = jax.lax.scan(body, (s, k), None, length=T_ROLL)
        _, lv = pol.apply(params, noisy(k, obs_f(s), a.noise), nbr)
        return s, tr, lv

    def gae(r, v, done, lv, g=0.98, lam=0.95):
        def b(carry, x):
            adv, nv = carry
            r_, v_, d_ = x
            nd = 1.0 - d_[:, None]
            delta = r_ + g * nv * nd - v_
            adv = delta + g * lam * nd * adv
            return (adv, v_), adv
        _, adv = jax.lax.scan(b, (jnp.zeros_like(lv), lv), (r, v, done.astype(jnp.float32)), reverse=True)
        return adv, adv + v

    @jax.jit
    def ppo_update(params, opt, tr, lv, k):
        o, act, lp0, v0, r, done, mp = tr
        adv, ret = gae(r, v0, done, lv)
        B = T_ROLL * E
        flat = lambda x: x.reshape((B,) + x.shape[2:])
        data = tuple(map(flat, (o, act, lp0, adv, ret)))

        def loss(p, o, act, lp0, adv, ret):
            logits, v = pol.apply(p, o, nbr)
            logp = jax.nn.log_softmax(logits)
            lp = jnp.take_along_axis(logp, act[..., None], -1)[..., 0]
            ratio = jnp.exp(lp - lp0)
            an = (adv - adv.mean()) / (adv.std() + 1e-8)
            pl = -jnp.minimum(ratio * an, jnp.clip(ratio, 0.8, 1.2) * an).mean()
            vl = ((v - ret) ** 2).mean()
            ent = -(jnp.exp(logp) * logp).sum(-1).mean()
            return pl + 0.5 * vl - 0.01 * ent, (pl, vl, ent)

        def epoch(carry, kk):
            p, op = carry
            perm = jax.random.permutation(kk, B).reshape(8, -1)
            def mb(carry, ix):
                p, op = carry
                (l, aux), gr = jax.value_and_grad(loss, has_aux=True)(p, *[d[ix] for d in data])
                up, op = tx.update(gr, op, p)
                return (optax.apply_updates(p, up), op), jnp.array(aux)
            (p, op), aux = jax.lax.scan(mb, (p, op), perm)
            return (p, op), aux.mean(0)
        (params, opt), aux = jax.lax.scan(epoch, (params, opt), jax.random.split(k, 4))
        return params, opt, aux.mean(0)

    @jax.jit
    def bc_update(params, opt, tr):
        o, act, lp0, v0, r, done, mp = tr
        def loss(p):
            logits, _ = pol.apply(p, o, nbr)
            return -jnp.take_along_axis(jax.nn.log_softmax(logits), mp[..., None], -1).mean()
        l, gr = jax.value_and_grad(loss)(params)
        up, opt = tx.update(gr, opt, params)
        return optax.apply_updates(params, up), opt, l

    t_start = time.time(); key = jax.random.fold_in(key, upd0)
    key, kr = jax.random.split(key)
    s = reset_all(kr)
    ep_ret, ep_stats = [], None
    for u in range(upd0, a.updates):
        key, k1, k2, k3 = jax.random.split(key, 4)
        if int(s.t[0]) >= sim.EP_LEN:
            st_np = np.asarray(s.stats).mean(0)
            veh = st_np[8] + st_np[9]
            ep_stats = dict(delay_per_veh=float((st_np[0] + st_np[7]) / max(veh, 1)), amb_delay=float(st_np[5] / max(st_np[4], 1)),
                            exits=float(st_np[2]))
            s = reset_all(k3)
        teacher = u < a.bc
        s, tr, lv = rollout(params, s, k1, teacher)
        if teacher:
            params, opt, l = bc_update(params, opt, tr); aux = np.array([float(l), 0, 0])
        else:
            params, opt, aux = ppo_update(params, opt, tr, lv, k2)
        rmean = float(tr[4].mean())
        if u % 10 == 0 or u == a.updates - 1:
            el = (time.time() - t_start) / 60
            rec = dict(update=u, reward=rmean, loss=[float(x) for x in np.asarray(aux)], min=round(el, 1), ep=ep_stats)
            log.append(rec); print(json.dumps(rec), flush=True)
        if u % 50 == 0 or u == a.updates - 1:
            pickle.dump(dict(params=jax.device_get(params), opt=jax.device_get(opt), update=u + 1, log=log), open(ck + ".tmp", "wb"))
            os.replace(ck + ".tmp", ck)
        if (time.time() - t_start) / 60 > a.max_min:
            pickle.dump(dict(params=jax.device_get(params), opt=jax.device_get(opt), update=u + 1, log=log), open(ck, "wb"))
            print("time budget reached; RESULT stopped at update", u + 1); return
    pickle.dump(dict(params=jax.device_get(params), opt=jax.device_get(opt), update=a.updates, log=log), open(ck, "wb"))
    print("RESULT training complete", a.updates, "updates; last episode", ep_stats)


if __name__ == "__main__":
    main()
