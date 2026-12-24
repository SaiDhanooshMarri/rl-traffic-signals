"""Vectorised vehicle-level traffic microsimulation in JAX (one env per call, vmap for thousands).

Concepts used: Intelligent Driver Model car-following (Treiber, Hennecke and Helbing, 2000);
lane-based FIFO links with turn lanes chosen by the next movement; point-of-entry spillback;
yellow/all-red lost time and a dilemma-zone rule; Poisson origin-destination demand with a morning
peak; a lane closure incident; max-pressure style pressure terms (Varaiya, 2013) for observations.

Each lane holds up to K vehicles ordered front (slot 0, nearest the stop line) to back.
dt = 1 s. Signals act every DEC = 5 s.
"""
import jax
import jax.numpy as jnp
import numpy as np
from typing import NamedTuple
import net as netmod

DT = 1.0
DEC = 5             # seconds per decision
YELLOW = 3
EP_LEN = 3600       # one morning-peak hour
# vehicle classes: 0 car, 1 truck, 2 bus, 3 ambulance
CLS_LEN = jnp.array([4.6, 12.0, 12.0, 6.2])
CLS_A = jnp.array([1.6, 0.8, 1.0, 2.2])
CLS_T = jnp.array([1.3, 1.8, 1.6, 0.9])
CLS_VF = jnp.array([1.0, 0.85, 0.85, 1.25])
B_COMF, S0 = 2.0, 2.0
CLS_P = jnp.array([0.84, 0.09, 0.07])


class Static:
    """Network arrays as jnp constants."""
    def __init__(self, n):
        self.n = n
        self.NL = n.NLK * 3                     # real lanes; row NL is a dummy sink
        self.K = netmod.K
        lid = np.arange(self.NL)
        self.L_link = jnp.array(lid // 3); self.L_idx = jnp.array(lid % 3)
        pad = lambda a, v: jnp.concatenate([jnp.asarray(a), jnp.array([v], jnp.asarray(a).dtype)])
        self.L_len = pad(n.llen[lid // 3], 1000.0)
        self.L_v0 = pad(n.lspeed[lid // 3], 10.0)
        self.L_active = pad(n.lane_active.reshape(-1), False)
        self.L_sink = pad(n.is_sink[lid // 3], False)
        self.L_sig = pad(n.lsig[lid // 3], -1)
        self.L_app = pad(n.ldir_app[lid // 3], 0)
        need = np.where(n.ldir_app[lid // 3] % 2 == 0, np.where(lid % 3 == 0, 1, 0), np.where(lid % 3 == 0, 3, 2))
        self.L_need = pad(need, 0)              # phase that gives this lane green
        self.nh = jnp.array(n.nh); self.mv = jnp.array(n.mv)
        self.allowed = jnp.array(n.allowed)
        self.src_lanes = jnp.array(n.src_link)
        self.ngate = n.ngate; self.S = n.nsig
        self.sig_in = jnp.array(n.sig_in); self.sig_out = jnp.array(n.sig_out); self.nbr = jnp.array(n.nbr)
        gx = n.xy[n.gates]
        self.gate_dist = jnp.array(np.hypot(gx[:, None, 0] - gx[None, :, 0], gx[:, None, 1] - gx[None, :, 1]))
        self.gate_xy = jnp.array(gx)
        # lanes of each signal approach [S, 4, 3] (dummy lane NL if missing)
        app = np.where(n.sig_in[:, :, None] >= 0, n.sig_in[:, :, None] * 3 + np.arange(3), self.NL)
        app = np.where(np.concatenate([n.lane_active, [[False] * 3]])[np.where(n.sig_in >= 0, n.sig_in, n.NLK)], app, self.NL)
        self.app_lanes = jnp.array(app)
        # downstream link for each approach lane: lane 0 left -> (a+1)%4 side, lanes 1,2 through -> (a+2)%4
        a = np.arange(4)[None, :, None]; l = np.arange(3)[None, None, :]
        side = np.where(l == 0, (a + 1) % 4, (a + 2) % 4)
        dl = np.take_along_axis(np.repeat(n.sig_out[:, :, None], 3, 2), side, 1)
        self.app_down = jnp.array(dl)          # [S,4,3] link id or -1
        # incident candidates: middle (through) lanes of arterial links into signals
        cand = np.where((n.lkind == netmod.ARTERIAL) & (n.lsig >= 0))[0]
        self.inc_cand = jnp.array(cand * 3 + 1)
        self.link_lane_active = jnp.array(n.lane_active)


class State(NamedTuple):
    pos: jnp.ndarray; vel: jnp.ndarray; dly: jnp.ndarray; cls: jnp.ndarray; dest: jnp.ndarray
    alt: jnp.ndarray; vid: jnp.ndarray; hf: jnp.ndarray; cnt: jnp.ndarray
    phase: jnp.ndarray; target: jnp.ndarray; yel: jnp.ndarray; tip: jnp.ndarray
    t: jnp.ndarray; key: jnp.ndarray; backlog: jnp.ndarray; vid_next: jnp.ndarray
    od: jnp.ndarray; amb_next: jnp.ndarray; amb_pend: jnp.ndarray
    inc_lane: jnp.ndarray; inc_t0: jnp.ndarray; inc_t1: jnp.ndarray
    stats: jnp.ndarray       # see STAT_NAMES
    lin: jnp.ndarray         # vehicles entering each link since the last decision
    crossed: jnp.ndarray     # [S,4,3] discharges per approach and movement since last decision


STAT_NAMES = ["delay", "stops", "exits", "exit_delay", "amb_exits", "amb_delay", "spill", "backlog_delay", "spawned", "amb_spawned"]


def profile(t):
    """Demand multiplier over the hour: shoulder -> peak around minute 25 -> shoulder."""
    return 0.35 + 0.65 * jnp.exp(-((t - 1500.0) / 800.0) ** 2)


def make_od(st, key, scale):
    """Random gravity-style OD matrix with a morning tidal bias toward the north-east (business district)."""
    k1, k2 = jax.random.split(key)
    gx = st.gate_xy
    attract = 1.0 + 1.6 * jax.nn.sigmoid((gx[:, 0] + gx[:, 1] - 1400.0) / 400.0)
    produce = 1.0 + 1.0 * jax.nn.sigmoid((1400.0 - gx[:, 0] - gx[:, 1]) / 400.0)
    w = jnp.exp(-st.gate_dist / 2500.0) * jax.random.uniform(k1, st.gate_dist.shape, minval=0.4, maxval=1.6)
    w = w * attract[None, :] * produce[:, None] * (st.gate_dist > 500.0)
    big = jnp.where(jnp.arange(st.ngate) >= st.ngate - 4, 2.2, 1.0)   # radial motorways carry more
    w = w * big[:, None] * jnp.sqrt(big[None, :])
    return scale * w / w.sum() * st.ngate * 0.16


def reset(st, key, scale=1.0, incident=True):
    NL1, K = st.NL + 1, st.K
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    f = jnp.zeros((NL1, K), jnp.float32); i = jnp.zeros((NL1, K), jnp.int32)
    inc_lane = jnp.where(incident & (jax.random.uniform(k3) < 0.75),
                         st.inc_cand[jax.random.randint(k4, (), 0, st.inc_cand.shape[0])], -1)
    t0 = jax.random.uniform(k5, minval=900.0, maxval=1800.0)
    return State(pos=f, vel=f, dly=f, cls=i, dest=i, alt=i, vid=i - 1, hf=jnp.zeros((NL1, K), bool),
                 cnt=jnp.zeros(NL1, jnp.int32),
                 phase=jnp.zeros(st.S, jnp.int32), target=jnp.zeros(st.S, jnp.int32), yel=jnp.zeros(st.S, jnp.int32),
                 tip=jnp.zeros(st.S, jnp.int32), t=jnp.zeros((), jnp.int32), key=k1,
                 backlog=jnp.zeros(st.ngate, jnp.int32), vid_next=jnp.zeros((), jnp.int32),
                 od=make_od(st, k2, scale), amb_next=jax.random.uniform(k2, minval=60.0, maxval=150.0),
                 amb_pend=-jnp.ones(st.ngate, jnp.int32),
                 inc_lane=inc_lane, inc_t0=t0, inc_t1=t0 + 1200.0,
                 stats=jnp.zeros(len(STAT_NAMES)), lin=jnp.zeros(st.n.NLK), crossed=jnp.zeros((st.S, 4, 3)))


def set_phase(st, s: State, act):
    """Request phases [S]; a change starts YELLOW seconds of yellow/all-red first."""
    change = (act != s.phase) & (s.yel == 0)
    return s._replace(target=jnp.where(change, act, s.target), yel=jnp.where(change, YELLOW, s.yel))


def _gather_last(s, lanes):
    j = jnp.clip(s.cnt[lanes] - 1, 0)
    has = s.cnt[lanes] > 0
    lp = jnp.where(has, s.pos[lanes, j], 1e3)
    ll = jnp.where(has, CLS_LEN[s.cls[lanes, j]], 0.0)
    lv = jnp.where(has, s.vel[lanes, j], 30.0)
    return lp, ll, lv, has


def choose_lane(st, s, link, mvn, closed_lane):
    """Best lane (most room) of `link` allowed for movement `mvn`; returns global lane id and room."""
    lanes = link[..., None] * 3 + jnp.arange(3)
    ok = st.allowed[link, mvn] & (lanes != closed_lane)
    lp, ll, _, _ = _gather_last(s, lanes)
    room = jnp.where(ok & (s.cnt[lanes] < st.K), lp - ll, -1e3)
    b = jnp.argmax(room, -1)
    return jnp.take_along_axis(lanes, b[..., None], -1)[..., 0], jnp.take_along_axis(room, b[..., None], -1)[..., 0]


def step(st, s: State):
    NL, K = st.NL, st.K
    key, kp, ks1, ks2, ks3, ks4, ka1, ka2 = jax.random.split(s.key, 8)
    t = s.t.astype(jnp.float32)
    inc_on = (t >= s.inc_t0) & (t < s.inc_t1) & (s.inc_lane >= 0)
    closed = jnp.where(inc_on, s.inc_lane, -5)
    inc_link = jnp.where(inc_on, s.inc_lane // 3, -5)
    # --- signals
    yel = jnp.maximum(s.yel - 1, 0)
    switch = (s.yel == 1)
    phase = jnp.where(switch, s.target, s.phase)
    tip = jnp.where(switch, 0, s.tip + 1)
    # --- front vehicle decisions (slot 0 of every lane)
    lanes = jnp.arange(NL + 1)
    valid = jnp.arange(K)[None, :] < s.cnt[:, None]
    link = jnp.concatenate([st.L_link, jnp.array([0])])
    d0, a0, c0 = s.dest[:, 0], s.alt[:, 0], s.cls[:, 0]
    nxt = st.nh[link, d0, a0]
    nxt_c = jnp.maximum(nxt, 0)
    mvn = st.mv[nxt_c, d0, a0]
    tgt, room = choose_lane(st, s, nxt_c, mvn, closed)
    space_ok = (nxt >= 0) & (room > S0 + 0.5)
    sig = st.L_sig; sc = jnp.maximum(sig, 0)
    is_sig = sig >= 0
    serve = phase[sc] == st.L_need
    green = jnp.where(is_sig, (yel == 0)[sc] & serve, True)
    amber = is_sig & (yel > 0)[sc] & (s.phase[sc] == st.L_need)
    dist0 = st.L_len - s.pos[:, 0]; v0f = s.vel[:, 0]
    dilemma = amber & (dist0 < v0f ** 2 / 6.0 + 1.0)
    go = st.L_sink | ((green | dilemma) & space_ok)
    go = go & (s.cnt > 0)
    blocked_spill = (s.cnt > 0) & green & ~st.L_sink & ~space_ok & (dist0 < 3.0)
    # --- IDM
    v0l = st.L_v0 * jnp.where(link == inc_link, 0.5, 1.0)
    v0 = v0l[:, None] * CLS_VF[s.cls]
    lenv = CLS_LEN[s.cls]
    lp_t, ll_t, lv_t, has_t = _gather_last(s, tgt)
    front_gap = jnp.where(st.L_sink, 1e3, jnp.where(go, dist0 + jnp.where(has_t, lp_t - ll_t, 200.0), dist0 - 0.5))
    front_vl = jnp.where(go, lv_t, 0.0)
    lead_pos = jnp.concatenate([jnp.zeros((NL + 1, 1)), s.pos[:, :-1]], 1)
    lead_len = jnp.concatenate([jnp.zeros((NL + 1, 1)), lenv[:, :-1]], 1)
    lead_vel = jnp.concatenate([front_vl[:, None], s.vel[:, :-1]], 1)
    gap = jnp.where(jnp.arange(K)[None, :] == 0, front_gap[:, None], lead_pos - lead_len - s.pos)
    v = s.vel; a = CLS_A[s.cls]
    sstar = S0 + v * CLS_T[s.cls] + v * (v - lead_vel) / (2 * jnp.sqrt(a * B_COMF))
    acc = a * (1 - (v / v0) ** 4 - (jnp.maximum(sstar, 0) / jnp.maximum(gap, 0.2)) ** 2)
    acc = jnp.clip(acc, -9.0, a)
    vn = jnp.clip(v + acc * DT, 0.0, v0 * 1.05)
    xn = s.pos + 0.5 * (v + vn) * DT
    # ordering constraint x_k <= x_{k-1} - len_{k-1} - 0.3, front limited by the stop line if no go
    c = jnp.concatenate([jnp.zeros((NL + 1, 1)), jnp.cumsum(lenv[:, :-1] + 0.3, 1)], 1)
    lim0 = jnp.where(go, 1e6, st.L_len - 0.05)
    z = (xn + c).at[:, 0].set(jnp.minimum(xn[:, 0], lim0))
    z = jax.lax.cummin(z, axis=1)
    xn2 = jnp.maximum(z - c, s.pos)
    vn = jnp.where(xn2 < xn - 1e-3, jnp.minimum(vn, jnp.maximum(xn2 - s.pos, 0.0)), vn)
    xn = jnp.where(valid, xn2, 0.0); vn = jnp.where(valid, vn, 0.0)
    # --- transfers
    over = go & (xn[:, 0] >= st.L_len)
    sink_exit = over & st.L_sink
    cand = over & ~st.L_sink & (lanes < NL)
    prio = v0l + 5.0 * jax.random.uniform(kp, (NL + 1,))
    seg = jnp.where(cand, tgt, NL)
    best = jax.ops.segment_max(jnp.where(cand, prio, -1.0), seg, num_segments=NL + 1)
    win = cand & (prio >= best[seg]) & (seg < NL)
    lose = cand & ~win
    xn = xn.at[:, 0].set(jnp.where(lose, st.L_len - 0.05, xn[:, 0]))
    vn = vn.at[:, 0].set(jnp.where(lose, jnp.minimum(vn[:, 0], 1.0), vn[:, 0]))
    # --- delay / stops bookkeeping (before moving vehicles)
    dly = s.dly + jnp.where(valid, jnp.clip(1.0 - vn / (v0l[:, None] * CLS_VF[s.cls]), 0.0, 1.0), 0.0) * DT
    stop_ev = valid & (vn < 0.5) & ~s.hf
    hf = jnp.where(vn < 0.5, True, jnp.where(vn > 3.0, False, s.hf)) & valid
    # payload of moving front vehicles
    p_pos = xn[:, 0] - st.L_len; p_vel = vn[:, 0]; p_cls = s.cls[:, 0]; p_dest = d0; p_alt = a0
    p_vid = s.vid[:, 0]; p_dly = dly[:, 0]; p_hf = hf[:, 0]
    exited = win | sink_exit
    st_add = jnp.zeros(len(STAT_NAMES))
    se = sink_exit & (lanes < NL)
    st_add = st_add.at[0].set(jnp.sum(jnp.where(valid, jnp.clip(1.0 - vn / (v0l[:, None] * CLS_VF[s.cls]), 0, 1), 0)))
    st_add = st_add.at[1].set(jnp.sum(stop_ev))
    st_add = st_add.at[2].set(jnp.sum(se)); st_add = st_add.at[3].set(jnp.sum(jnp.where(se, p_dly, 0.0)))
    st_add = st_add.at[4].set(jnp.sum(se & (p_cls == 3))); st_add = st_add.at[5].set(jnp.sum(jnp.where(se & (p_cls == 3), p_dly, 0.0)))
    st_add = st_add.at[6].set(jnp.sum(blocked_spill)); st_add = st_add.at[7].set(jnp.sum(s.backlog))

    def shift(arr, fill):
        r = jnp.concatenate([arr[:, 1:], jnp.full((NL + 1, 1), fill, arr.dtype)], 1)
        return jnp.where(exited[:, None], r, arr)
    pos = shift(xn, 0.0); vel = shift(vn, 0.0); dlyA = shift(dly, 0.0); cls = shift(s.cls, 0)
    dest = shift(s.dest, 0); alt = shift(s.alt, 0); vid = shift(s.vid, -1); hfA = shift(hf, False)
    cnt = s.cnt - exited.astype(jnp.int32)
    # insert winners at the back of their target lane
    ti = jnp.where(win, tgt, NL); slot = jnp.where(win, jnp.clip(cnt[ti], 0, K - 1), 0)
    lpn = jnp.where(cnt[ti] > 0, pos[ti, jnp.clip(cnt[ti] - 1, 0)] - CLS_LEN[cls[ti, jnp.clip(cnt[ti] - 1, 0)]] - 0.3, 1e3)
    ins_pos = jnp.clip(jnp.minimum(p_pos, lpn), 0.0)

    def put(arr, val):
        return arr.at[ti, slot].set(jnp.where(win, val, arr[ti, slot]))
    pos = put(pos, ins_pos); vel = put(vel, p_vel); dlyA = put(dlyA, p_dly); cls = put(cls, p_cls)
    dest = put(dest, p_dest); alt = put(alt, p_alt); vid = put(vid, p_vid); hfA = put(hfA, p_hf)
    cnt = cnt.at[ti].add(win.astype(jnp.int32))
    lin = s.lin.at[jnp.where(win, tgt // 3, 0)].add(win.astype(jnp.float32))
    mv_here = st.mv[link, d0, a0]
    cidx = jnp.where(win & is_sig, sc * 12 + st.L_app * 3 + mv_here, st.S * 12)
    crossed = jnp.concatenate([s.crossed.reshape(-1), jnp.zeros(1)]).at[cidx].add(1.0)[:-1].reshape(st.S, 4, 3)
    # --- demand: arrivals per gate, ambulances, spawning one vehicle per gate per step
    rate = s.od.sum(1) * profile(t)
    arr = jax.random.uniform(ks1, (st.ngate,)) < rate * DT
    backlog = s.backlog + arr.astype(jnp.int32)
    amb_due = t >= s.amb_next
    og = jax.random.randint(ka1, (), 0, st.ngate)
    far = st.gate_dist[og] > 1200.0
    dg = jax.random.categorical(ka2, jnp.where(far, 0.0, -1e9))
    amb_pend = jnp.where(amb_due & (s.amb_pend[og] < 0), s.amb_pend.at[og].set(dg), s.amb_pend)
    amb_next = jnp.where(amb_due, s.amb_next + 90.0 + 120.0 * jax.random.uniform(ka1), s.amb_next)
    isamb = amb_pend >= 0
    dsamp = jax.random.categorical(ks2, jnp.log(s.od + 1e-12), axis=1)
    dnew = jnp.where(isamb, amb_pend, dsamp)
    anew = jax.random.randint(ks3, (st.ngate,), 0, 3)
    cnew = jnp.where(isamb, 3, jax.random.categorical(ks4, jnp.log(CLS_P), shape=(st.ngate,)))
    want = isamb | (backlog > 0)
    src = st.src_lanes
    mv0 = st.mv[src, dnew, anew]
    sl, sroom = choose_lane(st, s._replace(pos=pos, cls=cls, cnt=cnt), src, mv0, -5)
    ok = want & (sroom > CLS_LEN[cnew] + S0 + 1.0)
    si = jnp.where(ok, sl, NL); ss = jnp.where(ok, jnp.clip(cnt[si], 0, K - 1), 0)
    lvs = jnp.where(cnt[si] > 0, vel[si, jnp.clip(cnt[si] - 1, 0)], 30.0)
    v_in = jnp.minimum(st.L_v0[si] * 0.8, lvs + 1.0)
    vids = s.vid_next + jnp.cumsum(ok.astype(jnp.int32)) - 1

    def put2(arr, val):
        return arr.at[si, ss].set(jnp.where(ok, val, arr[si, ss]))
    pos = put2(pos, jnp.zeros(st.ngate)); vel = put2(vel, v_in); dlyA = put2(dlyA, jnp.zeros(st.ngate)); cls = put2(cls, cnew)
    dest = put2(dest, dnew); alt = put2(alt, anew); vid = put2(vid, vids); hfA = put2(hfA, jnp.zeros(st.ngate, bool))
    cnt = cnt.at[si].add(ok.astype(jnp.int32))
    backlog = backlog - (ok & ~isamb).astype(jnp.int32)
    amb_pend = jnp.where(ok & isamb, -1, amb_pend)
    st_add = st_add.at[8].set(jnp.sum(ok & ~isamb)); st_add = st_add.at[9].set(jnp.sum(ok & isamb))
    # dummy row stays empty
    cnt = cnt.at[NL].set(0)
    return State(pos=pos, vel=vel, dly=dlyA, cls=cls, dest=dest, alt=alt, vid=vid, hf=hfA, cnt=cnt,
                 phase=phase, target=s.target, yel=yel, tip=tip, t=s.t + 1, key=key, backlog=backlog,
                 vid_next=s.vid_next + jnp.sum(ok), od=s.od, amb_next=amb_next, amb_pend=amb_pend,
                 inc_lane=s.inc_lane, inc_t0=s.inc_t0, inc_t1=s.inc_t1, stats=s.stats + st_add, lin=lin, crossed=crossed)


# ---------------------------------------------------------------- observations
OBS_DIM = 4 * 3 * 4 + 4 + 4 + 2 + 4 + 1   # 63


def lane_feats(st, s, cam_range=57.6):
    """Ground-truth per approach-lane features [S,4,3,4]: count, halted, moving within camera range (57.6 m), link occupancy."""
    L = st.app_lanes
    valid = jnp.arange(st.K)[None, :] < s.cnt[:, None]
    dist = st.L_len[:, None] - s.pos
    inr = valid & (dist < cam_range)
    c60 = inr.sum(1); h60 = (inr & (s.vel < 1.0)).sum(1); m60 = c60 - h60
    occ = s.cnt / st.K
    f = jnp.stack([c60 / 10.0, h60 / 10.0, m60 / 10.0, occ], -1)
    return f[L]


def amb_feat(st, s):
    valid = jnp.arange(st.K)[None, :] < s.cnt[:, None]
    dist = st.L_len[:, None] - s.pos
    a = jnp.where(valid & (s.cls == 3), 1.0 - dist / 320.0, 0.0).max(1)
    return a[st.app_lanes].max(-1)          # [S,4]


def obs(st, s, lf=None):
    """Per-signal observation [S, OBS_DIM]. `lf` lets the camera detector replace ground-truth lane features."""
    if lf is None:
        lf = lane_feats(st, s)
    occ = s.cnt / st.K
    out = st.sig_out
    lane_occ = occ[:-1].reshape(-1, 3)
    act = st.link_lane_active
    dn = jnp.where(out >= 0, (lane_occ[jnp.maximum(out, 0)] * act[jnp.maximum(out, 0)]).sum(-1) / act[jnp.maximum(out, 0)].sum(-1), 1.0)
    ph = jax.nn.one_hot(s.phase, 4)
    tod = jnp.full((st.S, 1), s.t / EP_LEN)
    return jnp.concatenate([lf.reshape(st.S, -1), dn, ph, (s.yel > 0)[:, None].astype(jnp.float32),
                            jnp.minimum(s.tip / 60.0, 2.0)[:, None], amb_feat(st, s), tod], -1)


def local_reward(st, s):
    valid = jnp.arange(st.K)[None, :] < s.cnt[:, None]
    halted = (valid & (s.vel < 1.0)).sum(1)
    amb_h = (valid & (s.vel < 1.0) & (s.cls == 3)).sum(1)
    q = halted[st.app_lanes].sum((1, 2)); qa = amb_h[st.app_lanes].sum((1, 2))
    return -(q / 10.0) - 3.0 * qa


def decision(st, s, act):
    """Apply phase requests then simulate DEC seconds."""
    s = set_phase(st, s, act)
    s = s._replace(lin=jnp.zeros_like(s.lin), crossed=jnp.zeros_like(s.crossed))
    s = jax.lax.fori_loop(0, DEC, lambda i, x: step(st, x), s)
    return s
