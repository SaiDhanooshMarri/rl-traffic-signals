"""Second version of the camera detector training: same images, labels and network as camera.py, better ambulance data.

Why: ambulances are about 1 in 200 vehicles, so the first detector saw only a handful per batch and learned to call them
trucks or buses. Here every batch is built from stored scenes (cam_v2_data.py):
  1/4 crops with a real ambulance, 1/4 crops where one car is swapped for an ambulance, 1/2 ordinary crops.
The network layout is unchanged, so the checkpoint loads anywhere the first one does (evaluate.py --det runs/cam_v2/det.pkl).
An ambulance is reported when its class probability passes a threshold picked on the val seeds; test seeds are only scored.

Concepts used: rare-class oversampling, copy-paste style augmentation, decision threshold tuned on a validation split.

Usage: python camera_v2.py train --steps 3000 --max_min 25 ; python camera_v2.py eval --split val ; python camera_v2.py bake ; python camera_v2.py eval --split test
"""
import argparse, glob, json, os, pickle, time
import jax, jax.numpy as jnp
import numpy as np
import optax
import sim, camera as cam

RANGE = cam.NCELL * cam.CELL
KEYS = ("valid", "d", "cls", "vid", "vel", "centre", "nl", "rank")


def load(split, out, limit=None):
    fs = sorted(glob.glob(os.path.join(out, "scenes", f"{split}_*.npz")))[:limit]
    fs = [f for f in fs if ".tmp" not in f]
    ds = [dict(np.load(f)) for f in fs]
    d = {k: np.concatenate([x[k] for x in ds]) for k in ds[0]}
    d["ep"] = np.concatenate([np.full(len(x["t"]), i) for i, x in enumerate(ds)])
    return d, len(fs)


def visible(d):
    return d["b_valid"] & (d["b_d"] >= 0) & (d["b_d"] < RANGE)


def render(a, b, t, key):
    """Stored scene -> network input and labels, exactly as camera.camera_pair does it."""
    aug = cam.make_aug(key)
    k1, k2 = jax.random.split(jax.random.fold_in(key, 7))
    x = jnp.concatenate([cam.finish(cam.raster(a, aug, t - 1), k1), cam.finish(cam.raster(b, aug, t), k2)], -1)
    c, h = cam.labels(b)
    return x, c, h


render_batch = jax.jit(jax.vmap(render))


def take(d, ix, swap=None):
    a = {k: d["a_" + k][ix].copy() for k in KEYS}; b = {k: d["b_" + k][ix].copy() for k in KEYS}
    if swap is not None:
        rng, rows = swap
        for r in rows:      # turn one visible car into an ambulance where the car behind leaves room for the longer body
            dist = b["d"][r]; nxt = np.concatenate([np.where(b["valid"][r][:, 1:], dist[:, 1:], 1e3), np.full((3, 1), 1e3)], 1)
            ok = b["valid"][r] & (b["cls"][r] == 0) & (dist >= 0) & (dist < RANGE) & (nxt - dist > 6.8)
            cand = np.argwhere(ok)
            if len(cand):
                l, j = cand[rng.integers(len(cand))]; vid = b["vid"][r, l, j]
                b["cls"][r, l, j] = 3; a["cls"][r][a["vid"][r] == vid] = 3
    return a, b, d["t"][ix]


def train(a):
    d, nf = load("train", a.out)
    vis = visible(d); amb = (vis & (d["b_cls"] == 3)).any((1, 2)); occ = vis.any((1, 2))
    I_amb, I_occ, I_all = np.where(amb)[0], np.where(occ & ~amb)[0], np.arange(len(amb))
    print(f"train files {nf}: {len(amb)} crops, {len(I_occ)} with traffic, {len(I_amb)} with an ambulance", flush=True)
    det = cam.Detector(); ck = os.path.join(a.out, "det.pkl")
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(a.lr, a.steps, 0.03), weight_decay=1e-4))
    if os.path.exists(ck):
        s = pickle.load(open(ck, "rb")); params, opt, step = s["params"], s["opt"], s["step"]
    else:
        params = pickle.load(open(a.init, "rb"))["params"]; opt, step = tx.init(params), 0

    @jax.jit
    def upd(p, o, x, c, h):
        l, g = jax.value_and_grad(cam.det_loss)(p, det, x, c, h, jnp.ones(len(x)))
        u, o = tx.update(g, o, p)
        return optax.apply_updates(p, u), o, l

    def save():
        pickle.dump(dict(params=jax.device_get(params), opt=jax.device_get(opt), step=step), open(ck + ".tmp", "wb")); os.replace(ck + ".tmp", ck)
    t0 = time.time(); B = a.batch; ls = []
    while step < a.steps and (time.time() - t0) / 60 < a.max_min:
        rng = np.random.default_rng(step)
        ix = np.concatenate([rng.choice(I_amb, B // 4), rng.choice(I_occ, B // 4 + 3 * B // 8), rng.choice(I_all, B - B // 2 - 3 * B // 8)])
        A, Bv, t = take(d, ix, (rng, range(B // 4, B // 2)))
        x, c, h = render_batch(A, Bv, t, jax.random.split(jax.random.PRNGKey(777000 + step), B))
        params, opt, l = upd(params, opt, x, c, h); ls.append(float(l)); step += 1
        if step % 100 == 0:
            print(json.dumps(dict(step=step, loss=round(np.mean(ls[-100:]), 4), min=round((time.time() - t0) / 60, 1))), flush=True); save()
    save(); print("RESULT trained to step", step, flush=True)


def infer(a, d, ix, ckpts):
    """Class probabilities [N,3,12,5], halted probability and labels for each checkpoint on the same images."""
    det = cam.Detector(); P = [pickle.load(open(c, "rb"))["params"] for c in ckpts]
    f = jax.jit(lambda p, x: (lambda o: (jax.nn.softmax(o[..., :5]), jax.nn.sigmoid(o[..., 5])))(det.apply(p, x)))
    outs = [([], []) for _ in P]; C_, H_ = [], []; B = 256
    for i in range(0, len(ix), B):
        j = ix[i:i + B]; pad = np.resize(j, B)
        A, Bv, t = take(d, pad)
        ks = jax.vmap(lambda q: jax.random.fold_in(jax.random.PRNGKey(4242), q))(jnp.asarray(pad))
        x, c, h = render_batch(A, Bv, t, ks); n = len(j)
        for o, p in zip(outs, P):
            pr, ha = f(p, x); o[0].append(np.asarray(pr, np.float32)[:n]); o[1].append(np.asarray(ha, np.float32)[:n])
        C_.append(np.asarray(c)[:n]); H_.append(np.asarray(h)[:n])
    return [(np.concatenate(o[0]), np.concatenate(o[1])) for o in outs], np.concatenate(C_), np.concatenate(H_)


def predict_class(p, thr=None):
    """Class per cell. thr None = plain argmax; otherwise ambulance where the cell is occupied and P(ambulance) >= thr."""
    if thr is None:
        return p.argmax(-1)
    rest = p.copy(); rest[..., 4] = 0
    base = np.where(p[..., 0] > 0.5, 0, 1 + rest[..., 1:4].argmax(-1))
    return np.where((p[..., 4] >= thr) & (p[..., 0] <= 0.5), 4, base)


def score(p, ha, c, h, w, thr=None):
    """w = weight of each crop (1 / sampling fraction). Counts are raw; precision uses the weights."""
    k = predict_class(p, thr); W = np.broadcast_to(w[:, None, None], c.shape)
    amb = c == 4; tp = amb & (k == 4); fp = ~amb & (k == 4)
    o, q = c > 0, k > 0
    return dict(threshold=thr, ambulances=int(amb.sum()), tp=int(tp.sum()), fp_raw=int(fp.sum()), fp_weighted=float(W[fp].sum()),
                fp_on_empty=int((fp & (c == 0)).sum()), fp_on_car_truck_bus=[int((fp & (c == i)).sum()) for i in (1, 2, 3)],
                amb_recall=float(tp.sum() / amb.sum()), amb_precision=float(tp.sum() / max(tp.sum() + W[fp].sum(), 1)),
                amb_seen_as=[int((amb & (k == i)).sum()) for i in range(5)],
                veh_precision=float(W[o & q].sum() / W[q].sum()), veh_recall=float(W[o & q].sum() / W[o].sum()),
                class_acc=float(W[(k == c) & o].sum() / W[o].sum()),
                halted_acc=float(W[((ha > 0.5) == (h > 0.5)) & o & q].sum() / W[o & q].sum()),
                lane_count_exact=float((((k > 0).sum(-1) == o.sum(-1)) * w[:, None]).sum() / (3 * w.sum())))


def bake(a):
    """Write det_drop_in.pkl: the val threshold folded into the ambulance output bias, so a plain argmax behaves like it."""
    s = pickle.load(open(os.path.join(a.out, "det.pkl"), "rb")); t = json.load(open(os.path.join(a.out, "threshold.json")))["new"]
    p = jax.tree.map(np.array, s["params"]); last = max(k for k in p["params"] if k.startswith("Dense"))
    assert p["params"][last]["bias"].shape == (18,)
    p["params"][last]["bias"][4::6] -= np.log(t / (1 - t))
    pickle.dump(dict(params=p, step=s["step"], threshold_baked=t), open(os.path.join(a.out, "det_drop_in.pkl"), "wb")); print("RESULT baked threshold", t)


def evaluate(a):
    d, nf = load(a.split, a.out, a.files)
    vis = visible(d); amb = (vis & (d["b_cls"] == 3)).any((1, 2)); occ = vis.any((1, 2))
    rng = np.random.default_rng(0); u = rng.random(len(amb))
    frac = np.where(amb, 1.0, np.where(occ, a.frac, a.frac / 10)); keep = u < frac
    ix = np.where(keep)[0]; w = 1.0 / frac[ix]
    print(f"{a.split}: {nf} episodes, {len(amb)} crops ({occ.sum()} with traffic, {amb.sum()} with ambulance), scoring {len(ix)}", flush=True)
    t0 = time.time(); names = dict(old=a.init, new=os.path.join(a.out, "det.pkl"), dropin=os.path.join(a.out, "det_drop_in.pkl"))
    names = {k: v for k, v in names.items() if os.path.exists(v)}
    outs, c, h = infer(a, d, ix, list(names.values())); res = dict(split=a.split, episodes=nf, crops_total=len(amb), crops_scored=len(ix), frac_other=a.frac,
        distinct_ambulances=len(np.unique((d["ep"][:, None, None] * 10**6 + d["b_vid"])[vis & (d["b_cls"] == 3)])))
    tf = os.path.join(a.out, "threshold.json"); thr = json.load(open(tf)) if os.path.exists(tf) else {}
    for (nm, (p, ha)) in zip(names, outs):
        res[nm + "_argmax"] = score(p, ha, c, h, w)
        if a.split == "val" and nm != "dropin":     # lowest threshold that still gives the target precision
            grid = [score(p, ha, c, h, w, t) for t in np.round(np.concatenate([np.arange(0.02, 1, 0.02), [0.985, 0.99, 0.995, 0.998, 0.999]]), 3).tolist()]
            good = [g for g in grid if g["amb_precision"] >= a.target]
            best = max(good, key=lambda g: g["amb_recall"]) if good else max(grid, key=lambda g: g["amb_precision"])
            thr[nm] = best["threshold"]; res[nm + "_grid"] = [[g["threshold"], round(g["amb_precision"], 3), round(g["amb_recall"], 3)] for g in grid[::4]]
        if nm in thr:
            res[nm + "_thr"] = score(p, ha, c, h, w, thr[nm])
        am = c == 4
        for tag, q in (("argmax", None), ("thr", thr.get(nm))):
            hit = am & (predict_class(p, q) == 4)
            res[f"{nm}_recall_by_cell_{tag}"] = [[int(am[..., i].sum()), int(hit[..., i].sum())] for i in range(cam.NCELL)]
    if a.split == "val":
        json.dump(thr, open(tf, "w"), indent=1)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(os.path.join(a.out, f"eval_{a.split}{a.tag}.json"), "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "bake", "eval"]); ap.add_argument("--out", default="runs/cam_v2"); ap.add_argument("--init", default="runs/cam/det.pkl")
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--max_min", type=float, default=25); ap.add_argument("--split", default="val"); ap.add_argument("--files", type=int)
    ap.add_argument("--frac", type=float, default=0.25); ap.add_argument("--target", type=float, default=0.95); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath("runs/cam"), "keep the first detector untouched"
    dict(train=train, bake=bake, eval=evaluate)[a.mode](a)
