"""Camera-triggered ambulance tracking: turns the detector's ambulance class into a position along a dispatched route.

What the tracker is told (dispatch): an ambulance has started at this gate, this is its planned route; and later, it arrived.
What it is never told: where the ambulance is. That comes only from the junction cameras:
  * every second the next four cameras on the route are read by the detector (two frames, as everywhere else),
  * two sightings that fit one vehicle driving along the route confirm the track; a single one does nothing,
  * between cameras the position is dead-reckoned, and it waits just before the next camera until that camera sees it,
  * a confirmed track that stays unseen for a minute at that point is dropped.
Before the first two sightings there is no corridor at all, so the first signal on a route gets little warning.

`truth_error` compares with the simulator and is used for reporting only.

Concepts used: gated nearest-neighbour data association, M-of-N track confirmation, dead reckoning along a known route.
"""
import jax, jax.numpy as jnp
import camera as cam
import controllers as C

NA, RMAX, CAMS = C.N_AMB, 48, 4
VIEW = cam.NCELL * cam.CELL                    # 57.6 m seen by each camera
WINDOW, LOST = 5.0, 60.0                       # s: second sighting needed within WINDOW; drop after LOST unseen


def init(st):
    f = jnp.zeros(NA); i = jnp.zeros(NA, jnp.int32)
    return dict(vid=i - 1, dest=i, alt=i, route=jnp.full((NA, RMAX), -1, jnp.int32), end=jnp.zeros((NA, RMAX)),
                x=f, xs=f, v=f, unseen=f, hits=i, conf=jnp.zeros(NA, bool), ever=jnp.zeros(NA, bool), t0=f, hit=jnp.zeros(NA, bool),
                m=jnp.zeros(8))      # metrics (on signalised streets): ambulance-s, confirmed s, sum |error|, s with error > 60 m, first fixes, sum of waits, dispatched, drops


def route_of(st, link, d, a):
    def hop(lk, _):
        nx = jnp.where(lk >= 0, st.nh[jnp.maximum(lk, 0), d, a], -1)
        return nx, lk
    _, r = jax.lax.scan(hop, link, None, length=RMAX)
    return r.astype(jnp.int32), jnp.cumsum(jnp.where(r >= 0, st.n_llen[jnp.maximum(r, 0)], 0.0))


def dispatch(st, s, tr):
    """Open a record (start gate + route) for new ambulances, close it for arrived ones. No positions are read."""
    K, NL = st.K, st.NL
    am = ((jnp.arange(K)[None, :] < s.cnt[:, None]) & (s.cls == 3)).at[NL].set(False).reshape(-1)
    idx = jnp.nonzero(am, size=2 * NA, fill_value=-1)[0]
    ids = jnp.where(idx >= 0, s.vid.reshape(-1)[jnp.maximum(idx, 0)], -7)
    tr = {**tr, "vid": jnp.where((tr["vid"][:, None] == ids[None]).any(1), tr["vid"], -1)}
    dead = tr["vid"] < 0
    for k in ("conf", "ever", "hit"):
        tr[k] = tr[k] & ~dead
    fresh = init(st)

    def add(tr, q):
        i, vid = q
        new = (vid >= 0) & ~(tr["vid"] == vid).any() & (tr["vid"] < 0).any()
        k = jnp.argmax(tr["vid"] < 0)
        lane, sl = jnp.maximum(i, 0) // K, jnp.maximum(i, 0) % K
        d, a = s.dest[lane, sl], s.alt[lane, sl]
        r, e = route_of(st, lane // 3, d, a)       # called within 5 s of the start, i.e. still on the start link
        rec = {q_: fresh[q_][0] for q_ in fresh if q_ != "m"}
        rec.update(vid=vid.astype(jnp.int32), dest=d, alt=a, route=r, end=e, t0=s.t.astype(jnp.float32))
        out = {q_: jnp.where(new, tr[q_].at[k].set(rec[q_]), tr[q_]) for q_ in rec}
        out["m"] = tr["m"].at[6].add(new)
        return out, None
    tr, _ = jax.lax.scan(add, tr, (idx, ids))
    return tr


def candidates(st, tr):
    """Route index of the next CAMS camera approaches not yet passed at the last sighting [NA,CAMS], -1 = none."""
    r = tr["route"]
    ok = (r >= 0) & (st.n_lsig[jnp.maximum(r, 0)] >= 0) & (tr["end"] > tr["xs"][:, None] - 3.0) & (tr["vid"][:, None] >= 0)
    return jax.vmap(lambda o: jnp.nonzero(o, size=CAMS, fill_value=-1)[0])(ok)


def look(st, det, params, s_prev, s, tr, key):
    """One second: read the candidate cameras, associate ambulance detections, move every track."""
    j = candidates(st, tr); jj = jnp.maximum(j, 0)
    link = jnp.where(j >= 0, jnp.take_along_axis(tr["route"], jj, 1), -1); lk = jnp.maximum(link, 0)
    lanes = st.app_lanes[st.n_lsig[lk], st.n_app[lk]]                      # [NA,CAMS,3]
    keys = jax.random.split(key, NA * CAMS)
    x, _, _ = jax.vmap(lambda ln, k: cam.camera_pair(st, s_prev, s, ln, k))(lanes.reshape(-1, 3), keys)
    out = det.apply(params, x)
    amb = (jnp.argmax(out[..., :5], -1) == 4).reshape(NA, CAMS, -1) & (link >= 0)[..., None]      # [NA,CAMS,36]
    cell = jnp.tile(jnp.arange(cam.NCELL), 3)
    end = jnp.take_along_axis(tr["end"], jj, 1)
    z = (end[..., None] - (cell + 0.5) * cam.CELL).reshape(NA, -1)         # progress along the route of each cell
    phys = (link[..., None] * cam.NCELL + cell).reshape(NA, -1)            # which piece of road it is
    amb = amb.reshape(NA, -1)
    dt = tr["unseen"] + 1.0
    known = tr["hits"] > 0
    lo = jnp.where(known, tr["xs"] - 8.0, -1.0); hi = jnp.where(known, tr["xs"] + 31.0 * dt + 10.0, 1e9)
    aim = jnp.where(known, tr["x"] + tr["v"], 0.0)                         # unseen so far: earliest point on the route

    def assoc(taken, q):
        i, want = q
        free = ~((jnp.abs(phys[i][:, None] - taken[None]) <= 2).any(1))
        ok = amb[i] & free & (z[i] >= lo[i]) & (z[i] <= hi[i]) & (tr["conf"][i] == want)
        b = jnp.argmin(jnp.where(ok, jnp.abs(z[i] - aim[i]), 1e9)); h = ok.any()
        n = i + NA * (1 - want.astype(jnp.int32))
        return taken.at[n].set(jnp.where(h, phys[i][b], -99)), (h, z[i][b])
    ii = jnp.tile(jnp.arange(NA), 2); want = jnp.repeat(jnp.array([True, False]), NA)
    _, (h2, z2) = jax.lax.scan(assoc, jnp.full(2 * NA, -99), (ii, want))   # confirmed tracks choose first
    h2 = h2.reshape(2, NA); hit = h2.any(0); zz = jnp.where(h2[0], z2[:NA], z2[NA:])
    # --- dead reckoning where nothing was seen
    cur = jnp.argmax(tr["end"] > tr["x"][:, None], 1)
    clk = jnp.maximum(jnp.take_along_axis(tr["route"], cur[:, None], 1)[:, 0], 0)
    cruise = 1.25 * st.n_lspeed[clk]
    vdr = jnp.minimum(tr["v"] + 1.0, cruise)
    iscam = (tr["route"] >= 0) & (st.n_lsig[jnp.maximum(tr["route"], 0)] >= 0)
    gate = jnp.where(iscam & (tr["end"] - VIEW > tr["xs"][:, None]), tr["end"] - VIEW + 7.0, 1e9).min(1)    # next camera's edge
    total = tr["end"].max(1)
    xdr = jnp.minimum(jnp.minimum(tr["x"] + vdr, gate), total - 1.0)
    vm = jnp.clip((zz - tr["xs"]) / dt, 0.0, 31.0)
    v = jnp.where(hit, jnp.where(known, 0.5 * tr["v"] + 0.5 * vm, cruise), vdr)
    x = jnp.where(hit, zz, jnp.where(known, xdr, 0.0)); xs = jnp.where(hit, zz, tr["xs"])
    unseen = jnp.where(hit, 0.0, tr["unseen"] + 1.0); hits = tr["hits"] + hit
    conf = tr["conf"] | (hits >= 2)
    waiting = x >= jnp.minimum(gate, total - 1.0) - 0.5
    giveup = known & ~hit & jnp.where(tr["conf"], (unseen > LOST) & waiting, unseen > WINDOW)
    drop = giveup & tr["conf"] & (gate < 1e8)       # (no camera left ahead = simply near the end of the route)
    hits = jnp.where(giveup, 0, hits); conf = conf & ~giveup
    xs = jnp.where(giveup & ~tr["conf"], 0.0, xs)
    on = tr["vid"] >= 0
    first = conf & on & ~tr["ever"]
    m = tr["m"].at[4].add(first.sum()).at[5].add(jnp.where(first, s.t - tr["t0"], 0.0).sum()).at[7].add((drop & on).sum())
    return {**tr, "x": x, "xs": xs, "v": v, "unseen": unseen, "hits": jnp.where(on, hits, 0), "conf": conf & on,
            "ever": tr["ever"] | first, "hit": hit & on, "m": m}


def estimate(st, tr):
    """Confirmed tracks as (ok, link, metres to the stop line, dest, alt) for controllers.corridor_plan."""
    j = jnp.argmax(tr["end"] > tr["x"][:, None], 1)[:, None]
    link = jnp.take_along_axis(tr["route"], j, 1)[:, 0]
    return tr["conf"] & (link >= 0), jnp.maximum(link, 0), jnp.take_along_axis(tr["end"], j, 1)[:, 0] - tr["x"], tr["dest"], tr["alt"]


def policy_feature(st, est):
    """Same meaning as sim.amb_feat [S,4], built from the tracks instead of the true positions."""
    ok, link, rem, _, _ = est
    sig = st.n_lsig[link]; use = ok & (sig >= 0)
    f = jnp.zeros((st.S + 1, 4)).at[jnp.where(use, sig, st.S), st.n_app[link]].max(jnp.where(use, 1.0 - rem / 320.0, 0.0))
    return f[:-1]


def truth_error(st, s, tr):
    """Reporting only: add this second's |estimated - true| progress along the route to the metrics,
    while the ambulance is on a street that leads to a signal (the motorways have no cameras and need no corridor)."""
    K, NL = st.K, st.NL
    val = (jnp.arange(K)[None, :] < s.cnt[:, None]).at[NL].set(False)

    def one(vid, r, e, x):
        hit = (val & (s.vid == vid)).reshape(-1); i = jnp.argmax(hit); lane = i // K
        k = jnp.argmax(r == lane // 3); start = e[k] - st.n_llen[lane // 3]
        return hit.any() & (r == lane // 3).any() & (st.n_lsig[lane // 3] >= 0), jnp.abs(start + s.pos[lane, i % K] - x)
    ok, err = jax.vmap(one)(tr["vid"], tr["route"], tr["end"], tr["x"])
    on = ok & (tr["vid"] >= 0); c = on & tr["conf"]
    return {**tr, "m": tr["m"].at[0].add(on.sum()).at[1].add(c.sum()).at[2].add(jnp.where(c, err, 0).sum()).at[3].add((c & (err > 60)).sum())}
