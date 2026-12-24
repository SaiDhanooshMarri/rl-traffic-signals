"""Signal controllers: fixed-time with green waves, max-pressure, and the ambulance corridor planner.

Concepts used: fixed-time coordination with offsets (classic signal timing practice); max-pressure control
(Varaiya, 2013); emergency-vehicle pre-emption generalised into a route-based green-wave planner.
"""
import jax
import jax.numpy as jnp
import numpy as np
import sim
import net as netmod

CYCLE = 80
SPLITS = jnp.array([30, 40, 70, 80])   # phase 0 until 30 s, 1 until 40, 2 until 70, 3 until 80


def fixed_time(st, s):
    n = st.n
    i = jnp.arange(st.S) % netmod.G; j = jnp.arange(st.S) // netmod.G
    off = (i * 13 + j * 13) % CYCLE      # ~green wave at 15 m/s along both axes
    tc = (s.t + off) % CYCLE
    return jnp.searchsorted(SPLITS, tc, side="right").astype(jnp.int32).clip(0, 3)


def pressure(st, s):
    """Pressure of every phase [S,4]: queued vehicles on served lanes minus vehicles per lane downstream."""
    L = st.app_lanes
    cnt = s.cnt.astype(jnp.float32)
    lane_cnt = cnt[:-1].reshape(-1, 3); act = st.link_lane_active
    down_l = jnp.maximum(st.app_down, 0)
    down = jnp.where(st.app_down >= 0, (lane_cnt[down_l] * act[down_l]).sum(-1) / act[down_l].sum(-1), 0.0)
    pr = jnp.where(L < st.NL, cnt[L] - down, 0.0)
    need = st.L_need[L]
    return jnp.stack([jnp.where(need == p, pr, 0.0).sum((1, 2)) for p in range(4)], -1)


def max_pressure(st, s, margin=2.0):
    p = pressure(st, s)
    best = jnp.argmax(p, -1)
    cur = jnp.take_along_axis(p, s.phase[:, None], 1)[:, 0]
    return jnp.where(p.max(-1) > cur + margin, best, s.phase).astype(jnp.int32)


def fixed_plan(st, s, p):
    """Fixed-time plan with tunable (cycle, left-turn share, share of axis 0, offset per block x, y)."""
    cyc, left, share, ox, oy = p
    i = jnp.arange(st.S) % netmod.G; j = jnp.arange(st.S) // netmod.G
    g = 1 - 2 * left
    ends = jnp.cumsum(jnp.array([g * share, left, g * (1 - share), left])) * cyc
    return jnp.searchsorted(ends, (s.t + i * ox + j * oy) % cyc, side="right").astype(jnp.int32).clip(0, 3)


def max_pressure_hold(st, s, p, age):
    """Max-pressure with a tunable switching margin p[0] and minimum green p[1]; age = seconds since the last switch."""
    return jnp.where(age >= p[1], max_pressure(st, s, p[0]), s.phase).astype(jnp.int32)


N_AMB, HOPS = 8, 6


def true_ambulances(st, s):
    """Exact simulator positions: (ok, link, metres to the stop line, dest, alt), each [N_AMB]."""
    NL, K = st.NL, st.K
    valid = jnp.arange(K)[None, :] < s.cnt[:, None]
    am = (valid & (s.cls == 3)).at[NL].set(False).reshape(-1)
    idx = jnp.nonzero(am, size=N_AMB, fill_value=-1)[0]
    ok = idx >= 0
    lane = jnp.where(ok, idx // K, 0); slot = jnp.where(ok, idx % K, 0)
    return ok, lane // 3, st.L_len[lane] - s.pos[lane, slot], s.dest[lane, slot], s.alt[lane, slot]


def corridor_plan(st, s, horizon=35.0, est=None, flush_max=1e3):
    """Green wave for ambulances: walk each planned route and pre-serve its movement at every signal it will reach
    within `horizon` seconds (earlier, by at most `flush_max` seconds, if a queue must be flushed first). `est` = ambulance positions in the format of
    true_ambulances, e.g. from the camera tracker; None = the simulator's true positions.
    Returns (override phase [S], override mask [S], plan [N_AMB, HOPS, 3] = (signal, phase, eta))."""
    ok, link, rem, d, a = true_ambulances(st, s) if est is None else est
    vamb = 1.25 * st.n_lspeed[link]

    def hop(carry, _):
        lk, eta = carry
        sig = jnp.where(lk >= 0, st.n_lsig[jnp.maximum(lk, 0)], -1)
        m = st.mv[jnp.maximum(lk, 0), d, a]
        app = st.n_app[jnp.maximum(lk, 0)]
        ph = jnp.where(app % 2 == 0, jnp.where(m == 0, 1, 0), jnp.where(m == 0, 3, 2))
        # queue ahead in the ambulance's likely lane costs ~2 s per vehicle to flush
        qlane = jnp.maximum(lk, 0) * 3 + jnp.where(m == 0, 0, 2)
        flush = jnp.minimum(2.0 * s.cnt[qlane], flush_max)
        out = jnp.stack([sig, ph, eta - flush], -1)
        nxt = st.nh[jnp.maximum(lk, 0), d, a]
        nxt = jnp.where(lk >= 0, nxt, -1)
        eta2 = eta + st.n_llen[jnp.maximum(nxt, 0)] / (1.25 * st.n_lspeed[jnp.maximum(nxt, 0)])
        return (nxt, eta2), out
    eta0 = rem / vamb
    _, plan = jax.lax.scan(hop, (jnp.where(ok, link, -1), eta0), None, length=HOPS)
    plan = jnp.transpose(plan, (1, 0, 2))          # [N_AMB, HOPS, 3]
    sigp = plan[..., 0].astype(jnp.int32); php = plan[..., 1].astype(jnp.int32); eta = plan[..., 2]
    use = (sigp >= 0) & (eta < horizon) & ok[:, None]
    seg = jnp.where(use, sigp, st.S).reshape(-1)
    e = jnp.where(use, eta, 1e9).reshape(-1)
    emin = jax.ops.segment_min(e, seg, num_segments=st.S + 1)[:-1]
    pick = (e <= emin[jnp.minimum(seg, st.S - 1)]) & (seg < st.S)
    ov = jnp.zeros(st.S + 1, jnp.int32).at[jnp.where(pick, seg, st.S)].set(php.reshape(-1))[:-1]
    mask = emin < 1e8
    return ov, mask, plan


def with_corridor(base):
    def ctrl(st, s, *a):
        act = base(st, s, *a)
        ov, m, _ = corridor_plan(st, s)
        return jnp.where(m, ov, act)
    return ctrl


def add_static(st):
    """Extra arrays the planner needs (kept separate so sim.Static stays small)."""
    n = st.n
    st.n_lsig = jnp.array(n.lsig); st.n_app = jnp.array(n.ldir_app)
    st.n_llen = jnp.array(n.llen); st.n_lspeed = jnp.array(n.lspeed)
    return st
