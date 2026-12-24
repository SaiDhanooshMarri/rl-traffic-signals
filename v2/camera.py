"""Intersection cameras: procedural top-down camera images of each approach, rendered on the GPU in JAX,
and a small CNN that detects vehicles per lane cell (class + halted) from two consecutive frames.

Concepts used: grid-cell (YOLO-style) detection heads that predict object presence and class per cell;
two-frame input so motion (halted vs moving) is observable; photometric augmentation (brightness, tint,
noise, building shadows, tree occlusion, blur) for robustness.

Each camera looks down one approach: 144 x 32 px at 0.4 m/px = 57.6 m of road (stop line at row 0) x 12.8 m.
Labels: 3 lanes x 12 cells (4.8 m) -> {empty, car, truck, bus, ambulance} + halted flag.

Usage: python camera.py train --out runs/cam --steps 6000 ; python camera.py eval --out runs/cam
"""
import argparse, os, pickle, json, time
import jax, jax.numpy as jnp
import numpy as np
import flax.linen as nn
import optax
import net, sim, controllers as C

H, W, RES = 144, 32, 0.4
NCELL, CELL = 12, 4.8
NV = 12                    # front vehicles per lane considered
CLS_W = jnp.array([1.85, 2.5, 2.55, 2.1])
PALETTE = jnp.array([[0.85, 0.85, 0.87], [0.08, 0.08, 0.1], [0.55, 0.56, 0.6], [0.7, 0.1, 0.1], [0.1, 0.2, 0.55],
                     [0.9, 0.9, 0.92], [0.25, 0.3, 0.32], [0.6, 0.45, 0.2], [0.15, 0.4, 0.25], [0.95, 0.75, 0.1]])


def approach_vehicles(st, s, lanes):
    """lanes [3] global ids (NL = missing). Returns per-vehicle arrays [3*NV]."""
    j = jnp.arange(NV)
    valid = (j[None, :] < s.cnt[lanes][:, None]) & (lanes[:, None] < st.NL)
    d = st.L_len[lanes][:, None] - s.pos[lanes][:, :NV]
    cls = s.cls[lanes][:, :NV]; vid = s.vid[lanes][:, :NV]; vel = s.vel[lanes][:, :NV]
    link = lanes // 3
    nl = jnp.where(lanes < st.NL, st.n_lnl[jnp.minimum(link, st.n.NLK - 1)], 2)
    li = lanes % 3
    rank = jnp.where(nl == 3, li, jnp.where(li == 2, 1, 0))
    centre = 1.15 + (rank + 0.5) * 3.5
    return dict(valid=valid, d=d, cls=cls, vid=vid, vel=vel, centre=jnp.broadcast_to(centre[:, None], d.shape),
                nl=nl, rank=rank)


def labels(v):
    """Per lane-rank cell labels [3,NCELL]: class (0 empty, 1+cls) and halted flag."""
    inr = v["valid"] & (v["d"] < NCELL * CELL) & (v["d"] >= 0)
    cell = jnp.clip((v["d"] / CELL).astype(jnp.int32), 0, NCELL - 1)
    rk = jnp.broadcast_to(v["rank"][:, None], cell.shape)
    idx = jnp.where(inr, rk * NCELL + cell, 3 * NCELL)
    c = jnp.zeros(3 * NCELL + 1, jnp.int32).at[idx.reshape(-1)].set((v["cls"] + 1).reshape(-1))[:-1]
    h = jnp.zeros(3 * NCELL + 1, jnp.float32).at[idx.reshape(-1)].set((v["vel"] < 1.0).reshape(-1).astype(jnp.float32))[:-1]
    return c.reshape(3, NCELL), h.reshape(3, NCELL)


def hash01(x, salt):
    x = (x * 1103515245 + 12345 + salt * 7919) & 0x7FFFFFFF
    return (x % 10007) / 10007.0


def raster(v, aug, t_flash):
    """Render one RGB frame [H,W,3] from vehicle dict v (lane coordinates). aug = dict of augmentation params."""
    u = (jnp.arange(H) + 0.5) * RES; w = (jnp.arange(W) + 0.5) * RES
    U, Wc = jnp.meshgrid(u, w, indexing="ij")
    # road: asphalt + noise, kerb, median line, lane dashes, stop line
    nl3 = v["nl"].max() == 3
    road_w = 1.15 + jnp.where(nl3, 3, 2) * 3.5
    img = jnp.full((H, W, 3), 0.32) + aug["tex"][..., None] * 0.05
    side = Wc > road_w + 0.1
    img = jnp.where(side[..., None], jnp.array([0.62, 0.6, 0.56]), img)
    img = jnp.where((jnp.abs(Wc - 0.9) < 0.15)[..., None], jnp.array([0.85, 0.7, 0.15]), img)
    for k in (1, 2):
        lw = 1.15 + k * 3.5
        dash = (jnp.abs(Wc - lw) < 0.09) & ((U % 6.0) < 3.0) & (lw < road_w - 0.5) & (U > 1.0)
        img = jnp.where(dash[..., None], 0.9, img)
    img = jnp.where(((U < 0.5) & (Wc < road_w))[..., None], 0.95, img)
    # shadows of vehicles (offset), then bodies
    vv = jax.tree.map(lambda x: x.reshape(-1), {k: v[k] for k in ("valid", "d", "cls", "vid", "centre")})
    jit_w = (hash01(vv["vid"], 3) - 0.5) * 0.5
    c = vv["centre"] + jit_w; L = sim.CLS_LEN[vv["cls"]]; Wd = CLS_W[vv["cls"]]
    du = U[..., None] - vv["d"]; dw = Wc[..., None] - c
    insh = vv["valid"] & (du > 0.3) & (du < L + 0.3) & (jnp.abs(dw - 0.35) < Wd / 2)
    img = jnp.where(insh.any(-1)[..., None], img * 0.55, img)
    inb = vv["valid"] & (du > 0) & (du < L) & (jnp.abs(dw) < Wd / 2)
    anyv = inb.any(-1)
    k = jnp.argmax(inb, -1)
    g = lambda x: jnp.take_along_axis(x, k[..., None], -1)[..., 0]
    lu = g(du); lw_ = g(dw); cl = vv["cls"][k]; Lk = L[k]; Wk = Wd[k]; vid = vv["vid"][k]
    body = PALETTE[(hash01(vid, 1) * 10).astype(jnp.int32) % 10]
    body = jnp.where((cl == 2)[..., None], jnp.array([0.9, 0.72, 0.12]) * (0.8 + 0.3 * hash01(vid, 2))[..., None], body)
    body = jnp.where((cl == 3)[..., None], jnp.array([0.95, 0.95, 0.95]), body)
    # truck: cab colour front 2.4 m, white trailer with ribs
    trailer = (cl == 1) & (lu > 2.6)
    body = jnp.where(trailer[..., None], jnp.array([0.86, 0.86, 0.84]) - 0.12 * ((lu % 1.2) < 0.12)[..., None], body)
    body = jnp.where(((cl == 1) & (lu > 2.3) & (lu <= 2.6))[..., None], 0.1, body)
    # windows: car windshield/rear window; bus side window bands; ambulance windshield
    ws = ((cl == 0) & (((lu > 0.9) & (lu < 1.6)) | ((lu > Lk - 1.1) & (lu < Lk - 0.6)))) | \
         ((cl == 3) & (lu > 0.8) & (lu < 1.5)) | ((cl == 1) & (lu > 0.3) & (lu < 0.9)) | \
         ((cl == 2) & ((lu < 0.8) | ((jnp.abs(lw_) > Wk / 2 - 0.35) & (lu > 1.0) & (lu < Lk - 0.5))))
    body = jnp.where(ws[..., None], jnp.array([0.1, 0.13, 0.17]), body)
    roof = (cl == 0) & (lu > 1.6) & (lu < Lk - 1.1) & (jnp.abs(lw_) < Wk / 2 - 0.25)
    body = jnp.where(roof[..., None], body * 1.08 + 0.03, body)
    busac = (cl == 2) & (lu > 4.0) & (lu < 6.0) & (jnp.abs(lw_) < 0.6)
    body = jnp.where(busac[..., None], 0.75, body)
    stripe = (cl == 3) & (lu > 2.5) & (lu < 3.1)
    body = jnp.where(stripe[..., None], jnp.array([0.85, 0.1, 0.1]), body)
    lbar = (cl == 3) & (lu > 1.6) & (lu < 2.0)
    flash = jnp.where(((t_flash % 2 == 0) ^ (lw_ > 0))[..., None], jnp.array([0.2, 0.3, 1.0]), jnp.array([1.0, 0.15, 0.15]))
    body = jnp.where(lbar[..., None], flash, body)
    edge = (jnp.abs(lw_) > Wk / 2 - 0.12) | (lu < 0.12) | (lu > Lk - 0.12)
    body = jnp.where(edge[..., None], body * 0.6, body)
    img = jnp.where(anyv[..., None], body, img)
    # photometric augmentation
    shade = (U > aug["sh0"]) & (U < aug["sh0"] + aug["shl"])
    img = jnp.where(shade[..., None], img * aug["shf"], img)
    tree = ((U - aug["tu"]) ** 2 + (Wc - aug["tw"]) ** 2) < aug["tr"] ** 2
    img = jnp.where(tree[..., None], img * 0.3 + jnp.array([0.08, 0.22, 0.08]) * 0.7, img)
    img = img * aug["bright"] * aug["tint"]
    return img


def make_aug(key, train=True):
    ks = jax.random.split(key, 9)
    u = lambda k, a, b: jax.random.uniform(k, minval=a, maxval=b)
    return dict(tex=jax.random.normal(ks[0], (H, W)) * 0.6,
                sh0=u(ks[1], 0, 60), shl=jnp.where(u(ks[2], 0, 1) < 0.4, u(ks[2], 5, 25), 0.0), shf=u(ks[3], 0.45, 0.75),
                tu=u(ks[4], 0, 60), tw=jnp.where(u(ks[5], 0, 1) < 0.25, u(ks[5], 8, 14), -50.0), tr=u(ks[6], 1.5, 3.5),
                bright=u(ks[7], 0.65, 1.3), tint=1.0 + 0.04 * jax.random.normal(ks[8], (3,)))


def finish(img, key):
    k1, _ = jax.random.split(key)
    p = jnp.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    img = 0.5 * img + 0.125 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
    return jnp.clip(img + 0.03 * jax.random.normal(k1, img.shape), 0, 1)


def camera_pair(st, s_prev, s, lanes, key):
    """Two-frame observation [H,W,6] + labels for the approach `lanes`."""
    aug = make_aug(key)
    v1 = approach_vehicles(st, s_prev, lanes); v2 = approach_vehicles(st, s, lanes)
    k1, k2 = jax.random.split(jax.random.fold_in(key, 7))
    i1 = finish(raster(v1, aug, s.t - 1), k1); i2 = finish(raster(v2, aug, s.t), k2)
    c, h = labels(v2)
    return jnp.concatenate([i1, i2], -1), c, h


class Detector(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Conv(24, (3, 3))(x))
        x = nn.relu(nn.Conv(32, (3, 3), strides=(2, 2))(x))       # 72 x 16
        x = nn.relu(nn.Conv(48, (3, 3))(x))
        x = nn.relu(nn.Conv(64, (3, 3), strides=(2, 2))(x))       # 36 x 8
        x = nn.relu(nn.Conv(64, (3, 3))(x))
        x = nn.relu(nn.Conv(96, (3, 3), strides=(3, 2))(x))       # 12 x 4
        x = x.reshape(x.shape[:-2] + (-1,))                        # [...,12, 4*96]
        x = nn.relu(nn.Dense(192)(x))
        out = nn.Dense(3 * 6)(x).reshape(x.shape[:-1] + (3, 6))    # [...,12,3,6]
        return jnp.swapaxes(out, -3, -2)                           # [...,3 lanes,12 cells, 5 cls + halted]


def det_lane_feats(out, valid_rank):
    """Detector output -> camera lane features (count, halted, moving)/10 per lane rank [...,3,3]."""
    p = jax.nn.softmax(out[..., :5], -1)
    occ = 1.0 - p[..., 0]
    occ = jnp.where(occ > 0.5, 1.0, 0.0)
    hal = occ * (jax.nn.sigmoid(out[..., 5]) > 0.5)
    c = occ.sum(-1); hh = hal.sum(-1)
    return jnp.stack([c, hh, c - hh], -1) / 10.0 * valid_rank[..., None]


def add_static(st):
    st.n_lnl = jnp.array(st.n.lnl)
    return st


# ------------------------------------------------------------------ data + training
def sample_batch(st, key, n_env=8, warm=(150, 700)):
    """Simulate n_env cities under max-pressure to a random time, then render every approach camera."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    scales = jax.random.uniform(k1, (n_env,), minval=0.4, maxval=0.8)
    T = jax.random.randint(k2, (), warm[0], warm[1])
    def one(kk, sc):
        s = sim.reset(st, kk, sc)
        s = jax.lax.fori_loop(0, T, lambda i, x: sim.decision(st, x, C.max_pressure(st, x)), s)
        s = sim.set_phase(st, s, C.max_pressure(st, s))
        s = jax.lax.fori_loop(0, sim.DEC - 1, lambda i, x: sim.step(st, x), s)
        return s, sim.step(st, s)
    sp, s = jax.vmap(one)(jax.random.split(k3, n_env), scales)
    lanes = st.app_lanes.reshape(-1, 3)                       # [S*4,3]
    keys = jax.random.split(k4, n_env * lanes.shape[0]).reshape(n_env, lanes.shape[0], 2)
    f = jax.vmap(lambda a, b, kk: jax.vmap(lambda ln, k_: camera_pair(st, a, b, ln, k_))(lanes, kk))
    x, c, h = f(sp, s, keys)
    has = (lanes < st.NL).any(-1)
    return x.reshape((-1,) + x.shape[2:]), c.reshape((-1, 3, NCELL)), h.reshape((-1, 3, NCELL)), jnp.tile(has, n_env)


def det_loss(params, det, x, c, h, m):
    out = det.apply(params, x)
    ce = optax.softmax_cross_entropy_with_integer_labels(out[..., :5], c)
    wgt = jnp.where(c > 0, 2.0, 1.0)
    occ = c > 0
    bh = optax.sigmoid_binary_cross_entropy(out[..., 5], h) * occ
    return ((ce * wgt).mean((1, 2)) * m).sum() / m.sum() + (bh.mean((1, 2)) * m).sum() / m.sum()


def metrics(out, c, h, m):
    pc = jnp.argmax(out[..., :5], -1)
    mm = m[:, None, None]
    tp = ((pc > 0) & (c > 0) & mm).sum(); fp = ((pc > 0) & (c == 0) & mm).sum(); fn = ((pc == 0) & (c > 0) & mm).sum()
    cls_ok = ((pc == c) & (c > 0) & mm).sum() / jnp.maximum(((c > 0) & mm).sum(), 1)
    amb_rec = ((pc == 4) & (c == 4) & mm).sum() / jnp.maximum(((c == 4) & mm).sum(), 1)
    hal_ok = (((jax.nn.sigmoid(out[..., 5]) > 0.5) == (h > 0.5)) & (c > 0) & (pc > 0) & mm).sum() / jnp.maximum(((c > 0) & (pc > 0) & mm).sum(), 1)
    cnt_err = jnp.abs((pc > 0).sum(-1) - (c > 0).sum(-1)) * m[:, None]
    return dict(precision=tp / jnp.maximum(tp + fp, 1), recall=tp / jnp.maximum(tp + fn, 1), class_acc=cls_ok,
                ambulance_recall=amb_rec, halted_acc=hal_ok, lane_count_mae=cnt_err.sum() / (3 * m.sum()),
                lane_count_exact=((cnt_err == 0) * m[:, None]).sum() / (3 * m.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "sample"]); ap.add_argument("--out", default="runs/cam")
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--nenv", type=int, default=2); ap.add_argument("--max_min", type=float, default=150)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    n = net.build(); st = add_static(C.add_static(sim.Static(n)))
    det = Detector()
    sb = jax.jit(lambda k: sample_batch(st, k, n_env=a.nenv))
    if a.mode == "sample":   # save a few example crops for the README / video
        x, c, h, m = sb(jax.random.PRNGKey(5))
        np.savez_compressed(os.path.join(a.out, "samples.npz"), x=np.asarray(x[:64]), c=np.asarray(c[:64]))
        print("RESULT saved samples"); return
    ck = os.path.join(a.out, "det.pkl")
    if a.mode == "eval":
        params = pickle.load(open(ck, "rb"))["params"]
        acc = []
        for i in range(6):
            x, c, h, m = sb(jax.random.PRNGKey(90000 + i))
            acc.append({k: float(v) for k, v in metrics(det.apply(params, x), c, h, m).items()})
        res = {k: float(np.mean([r[k] for r in acc])) for k in acc[0]}
        json.dump(res, open(os.path.join(a.out, "detector_eval.json"), "w"), indent=1)
        print("RESULT detector", json.dumps(res)); return
    key = jax.random.PRNGKey(1)
    params = det.init(key, jnp.zeros((1, H, W, 6)))
    tx = optax.adamw(optax.cosine_decay_schedule(1e-3, a.steps, 0.05), weight_decay=1e-4)
    opt = tx.init(params); step0 = 0
    if os.path.exists(ck):
        d = pickle.load(open(ck, "rb")); params, opt, step0 = d["params"], d["opt"], d["step"]

    @jax.jit
    def upd(params, opt, x, c, h, m, k):
        perm = jax.random.permutation(k, x.shape[0]).reshape(-1, 256)
        def mb(carry, ix):
            p, o = carry
            l, g = jax.value_and_grad(det_loss)(p, det, x[ix], c[ix], h[ix], m[ix])
            u, o = tx.update(g, o, p)
            return (optax.apply_updates(p, u), o), l
        (params, opt), l = jax.lax.scan(mb, (params, opt), perm)
        return params, opt, l.mean()
    t0 = time.time(); s_ = step0
    while s_ < a.steps:
        key, kb, ku = jax.random.split(key, 3)
        x, c, h, m = sb(jax.random.fold_in(kb, s_))
        for r in range(4):       # reuse each rendered batch a few times (rendering dominates)
            params, opt, l = upd(params, opt, x, c, h, m, jax.random.fold_in(ku, r))
            s_ += 4
        if s_ % 200 < 16:
            mt = {k: round(float(v), 3) for k, v in metrics(det.apply(params, x[:512]), c[:512], h[:512], m[:512]).items()}
            print(json.dumps(dict(step=s_, loss=float(l), min=round((time.time() - t0) / 60, 1), **mt)), flush=True)
            pickle.dump(dict(params=jax.device_get(params), opt=jax.device_get(opt), step=s_), open(ck, "wb"))
        if (time.time() - t0) / 60 > a.max_min:
            break
    pickle.dump(dict(params=jax.device_get(params), opt=jax.device_get(opt), step=s_), open(ck, "wb"))
    print("RESULT detector trained to step", s_)


if __name__ == "__main__":
    main()
