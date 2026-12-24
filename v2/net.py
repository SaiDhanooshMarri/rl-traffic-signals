"""City road network for the v2 traffic simulator (pure numpy, built once).

Concepts used: link-node road graphs and turn-movement routing as in standard traffic assignment;
shortest paths by value iteration (Bellman-Ford) on the link graph so U-turns can be banned;
right-hand traffic with protected left-turn lanes.

Layout (metres, y up):
  * 8 x 8 signalised grid, 200 m blocks. Rows/columns 2 and 5 are 3-lane arterials (54 km/h),
    the others 2-lane local streets (40 km/h). Every approach has a left-turn lane.
  * A 3-lane ring motorway (90 km/h) 350 m outside the grid, joined to the four arterials by
    interchanges (on/off ramps, unsignalised merges and diverges).
  * An elevated east-west expressway (flyover) crossing the city at y = 700 m, ring to ring,
    grade-separated from every street it passes over.
  * Gates (origins/destinations): every local street end and four radial motorways at the ring corners.
"""
import numpy as np

G = 8                 # grid size
BLOCK = 200.0
RING = 350.0          # ring offset from the grid edge
ART = (2, 5)          # arterial row/column indexes
K = 48                # vehicle slots per lane
MAXSEG = 300.0        # longest link
SETBACK = 12.0        # stop line distance from a signalised node centre
LANE_W = 3.5
N_ALT = 3             # route alternatives per destination

# link kinds
LOCAL, ARTERIAL, RAMP, RING_K, EXPRESS, GATE_IN, GATE_OUT = range(7)
KIND_SPEED = {LOCAL: 11.0, ARTERIAL: 15.0, RAMP: 15.0, RING_K: 25.0, EXPRESS: 25.0, GATE_IN: 13.0, GATE_OUT: 13.0}
KIND_LANES = {LOCAL: 2, ARTERIAL: 3, RAMP: 2, RING_K: 3, EXPRESS: 3, GATE_IN: 2, GATE_OUT: 2}


class Net:
    pass


def build(seed=0):
    nodes, nkind = [], []           # nkind: 0 signal, 1 free, 2 gate
    idx = {}

    def node(xy, kind):
        key = (round(xy[0], 1), round(xy[1], 1))
        if key in idx:
            return idx[key]
        idx[key] = len(nodes); nodes.append(xy); nkind.append(kind)
        return idx[key]

    for j in range(G):
        for i in range(G):
            node((i * BLOCK, j * BLOCK), 0)
    lo, hi = -RING, (G - 1) * BLOCK + RING
    links = []  # (a, b, kind, elevated)

    def road(pa, pb, kind, elev=False, ka=1, kb=1, both=True):
        """Straight road from point pa to pb, split into <= MAXSEG links with free intermediate nodes."""
        a, b = node(pa, ka), node(pb, kb)
        L = np.hypot(pb[0] - pa[0], pb[1] - pa[1]); n = int(np.ceil(L / MAXSEG))
        pts = [a] + [node((pa[0] + (pb[0] - pa[0]) * t / n, pa[1] + (pb[1] - pa[1]) * t / n), 1) for t in range(1, n)] + [b]
        for u, v in zip(pts[:-1], pts[1:]):
            links.append((u, v, kind, elev))
            if both:
                links.append((v, u, kind, elev))

    # grid streets
    for j in range(G):
        for i in range(G - 1):
            k = ARTERIAL if j in ART else LOCAL
            road((i * BLOCK, j * BLOCK), ((i + 1) * BLOCK, j * BLOCK), k, ka=0, kb=0)
    for i in range(G):
        for j in range(G - 1):
            k = ARTERIAL if i in ART else LOCAL
            road((i * BLOCK, j * BLOCK), (i * BLOCK, (j + 1) * BLOCK), k, ka=0, kb=0)
    # ring motorway: corners + interchange nodes on each side
    side_stops = sorted(set([a * BLOCK for a in ART] + [3.5 * BLOCK]))
    for side in range(4):
        cs = [lo] + side_stops + [hi]
        for s0, s1 in zip(cs[:-1], cs[1:]):
            if side == 0:   road((s0, lo), (s1, lo), RING_K)      # south
            elif side == 1: road((hi, s0), (hi, s1), RING_K)      # east
            elif side == 2: road((s0, hi), (s1, hi), RING_K)      # north
            else:           road((lo, s0), (lo, s1), RING_K)      # west
    # arterial ramps to the ring interchanges
    for a in ART:
        y = a * BLOCK
        road((lo, y), (0.0, y), RAMP, kb=0); road(((G - 1) * BLOCK, y), (hi, y), RAMP, ka=0)
        road((y, lo), (y, 0.0), RAMP, kb=0); road((y, (G - 1) * BLOCK), (y, hi), RAMP, ka=0)
    # elevated expressway (flyover) between the west and east ring nodes at y = 700
    road((lo, 3.5 * BLOCK), (hi, 3.5 * BLOCK), EXPRESS, elev=True)
    # gates on local street ends
    gates = []
    for t in range(G):
        if t in ART:
            continue
        for (p, q) in [((t * BLOCK, 0.0), (t * BLOCK, -150.0)), ((t * BLOCK, (G - 1) * BLOCK), (t * BLOCK, (G - 1) * BLOCK + 150.0)),
                       ((0.0, t * BLOCK), (-150.0, t * BLOCK)), (((G - 1) * BLOCK, t * BLOCK), ((G - 1) * BLOCK + 150.0, t * BLOCK))]:
            gn = node(q, 2); gates.append(gn)
            links.append((gn, idx[(round(p[0], 1), round(p[1], 1))], GATE_IN, False))
            links.append((idx[(round(p[0], 1), round(p[1], 1))], gn, GATE_OUT, False))
    # radial motorways at the ring corners
    for (cx, cy, dx, dy) in [(lo, lo, -1, -1), (hi, lo, 1, -1), (hi, hi, 1, 1), (lo, hi, -1, 1)]:
        gn = node((cx + 180 * dx, cy + 180 * dy), 2); gates.append(gn)
        c = idx[(round(cx, 1), round(cy, 1))]
        links.append((gn, c, GATE_IN, False)); links.append((c, gn, GATE_OUT, False))

    n = Net()
    n.xy = np.array(nodes, np.float32); n.nkind = np.array(nkind, np.int32)
    NN, NLK = len(nodes), len(links)
    n.la = np.array([l[0] for l in links], np.int32); n.lb = np.array([l[1] for l in links], np.int32)
    n.lkind = np.array([l[2] for l in links], np.int32); n.lelev = np.array([l[3] for l in links], bool)
    d = n.xy[n.lb] - n.xy[n.la]; geo = np.hypot(d[:, 0], d[:, 1])
    n.ldir = d / geo[:, None]
    n.head = np.arctan2(d[:, 1], d[:, 0]).astype(np.float32)
    sa = np.where(n.nkind[n.la] == 0, SETBACK, 0.0); sb = np.where(n.nkind[n.lb] == 0, SETBACK, 0.0)
    n.setback_a, n.setback_b = sa.astype(np.float32), sb.astype(np.float32)
    n.llen = (geo - sa - sb).astype(np.float32)
    assert n.llen.max() <= MAXSEG + 1 and n.llen.min() > 50
    n.lspeed = np.array([KIND_SPEED[k] for k in n.lkind], np.float32)
    n.lnl = np.array([KIND_LANES[k] for k in n.lkind], np.int32)
    n.gates = np.array(gates, np.int32); n.ngate = len(gates)
    n.gate_of_node = -np.ones(NN, np.int32); n.gate_of_node[n.gates] = np.arange(n.ngate)
    n.src_link = np.array([np.where((n.la == g) & (n.lkind == GATE_IN))[0][0] for g in gates], np.int32)
    n.is_sink = n.lkind == GATE_OUT
    n.reverse = np.array([np.where((n.la == n.lb[l]) & (n.lb == n.la[l]))[0][0] for l in range(NLK)], np.int32)
    # signal nodes = grid nodes 0..63; approach direction of each link at its end node
    n.nsig = G * G
    n.lsig = np.where(n.nkind[n.lb] == 0, n.lb, -1).astype(np.int32)
    ang = np.degrees(n.head)
    # heading east -> came from W (3); north -> from S (2); west -> from E (1); south -> from N (0)
    hd = np.round(ang / 90).astype(int) % 4          # 0 E, 1 N, 2 W, 3 S
    n.ldir_app = np.where(n.lsig >= 0, np.array([3, 2, 1, 0])[hd], -1).astype(np.int32)
    # node -> incoming link per approach and outgoing link per direction (signal nodes)
    n.sig_in = -np.ones((n.nsig, 4), np.int32); n.sig_out = -np.ones((n.nsig, 4), np.int32)
    out_code = np.array([1, 0, 3, 2])[hd]  # outgoing heading E -> towards E side(1); N -> N side(0); W->3; S->2
    for l in range(NLK):
        if n.lsig[l] >= 0:
            n.sig_in[n.lsig[l], n.ldir_app[l]] = l
        if n.nkind[n.la[l]] == 0:
            n.sig_out[n.la[l], out_code[l]] = l
    # neighbours (N, E, S, W) on the grid, -1 if none
    n.nbr = -np.ones((n.nsig, 4), np.int32)
    for j in range(G):
        for i in range(G):
            s = j * G + i
            for k, (di, dj) in enumerate([(0, 1), (1, 0), (0, -1), (-1, 0)]):
                if 0 <= i + di < G and 0 <= j + dj < G:
                    n.nbr[s, k] = (j + dj) * G + i + di
    # turn movement between consecutive links: 0 left, 1 through, 2 right, -1 banned (U-turn)
    succ = [np.where(n.la == n.lb[l])[0] for l in range(NLK)]

    def move(l, m):
        dl = (n.head[m] - n.head[l] + np.pi) % (2 * np.pi) - np.pi
        if abs(dl) > np.radians(150):
            return -1
        return 0 if dl > np.radians(30) else (2 if dl < -np.radians(30) else 1)

    # lane slots: 0 = left (median side), 1 = middle through, 2 = right; active per link lane count
    n.lane_active = np.zeros((NLK, 3), bool)
    for l in range(NLK):
        n.lane_active[l] = [True, n.lnl[l] == 3, True]
    # which lanes may make which movement at the link's end node
    n.allowed = np.zeros((NLK, 3, 3), bool)   # [link, movement, lane]
    for l in range(NLK):
        if n.lsig[l] >= 0:
            n.allowed[l, 0] = [True, False, False]
            n.allowed[l, 1] = [False, True, True]
            n.allowed[l, 2] = [False, False, True]
        else:
            n.allowed[l, :, :] = True
        n.allowed[l] &= n.lane_active[l][None, :]
    # routing: link-graph value iteration per destination gate, N_ALT perturbed cost sets
    rng = np.random.default_rng(seed)
    n.nh = -np.ones((NLK, n.ngate, N_ALT), np.int32)
    n.mv = np.ones((NLK, n.ngate, N_ALT), np.int32)
    n.cost = np.zeros((NLK, n.ngate, N_ALT), np.float32)
    tt = n.llen / n.lspeed + np.where(n.lsig >= 0, 15.0, 0.0)  # free time + expected signal wait
    pairs = [(l, m, move(l, m)) for l in range(NLK) for m in succ[l]]
    pairs = [p for p in pairs if p[2] >= 0]
    pl = np.array([p[0] for p in pairs]); pm = np.array([p[1] for p in pairs]); pmv = np.array([p[2] for p in pairs])
    n.move_of = {(int(a), int(b)): int(c) for a, b, c in pairs}
    for a in range(N_ALT):
        c_l = tt * (1.0 if a == 0 else rng.uniform(0.75, 1.35, NLK))
        turn_pen = np.where(pmv == 1, 0.0, 6.0 + 4.0 * a)
        for gi, gnode in enumerate(n.gates):
            cost = np.full(NLK, 1e9)
            dest_links = np.where((n.lb == gnode) & n.is_sink)[0]
            cost[dest_links] = c_l[dest_links]
            for _ in range(200):
                cand = c_l[pl] + turn_pen + cost[pm]
                best = np.full(NLK, 1e9); np.minimum.at(best, pl, cand)
                best[dest_links] = c_l[dest_links]
                if np.allclose(best, cost):
                    break
                cost = best
            n.cost[:, gi, a] = cost
            cand = c_l[pl] + turn_pen + cost[pm]
            order = np.lexsort((cand, pl))
            first = np.unique(pl[order], return_index=True)
            for l, k in zip(first[0], first[1]):
                if l in dest_links:
                    continue
                n.nh[l, gi, a] = pm[order][k]; n.mv[l, gi, a] = pmv[order][k]
    n.NLK = NLK; n.NN = NN
    # dense movement table used by the camera labels / predictor: movement for every (link, next link)
    return n


def lane_xy(n, link, lane, pos):
    """World position (metres) of a point `pos` metres along `lane` of `link` (lane 0 = median side)."""
    link = np.asarray(link); lane = np.asarray(lane)
    nl = n.lnl[link]
    rank = np.where(nl == 3, lane, np.where(lane == 2, 1, 0))
    off = 0.6 + (rank + 0.5) * LANE_W
    start = n.xy[n.la[link]] + n.ldir[link] * n.setback_a[link][..., None]
    d = n.ldir[link]
    right = np.stack([d[..., 1], -d[..., 0]], -1)
    return start + d * np.asarray(pos)[..., None] + right * off[..., None]


if __name__ == "__main__":
    import time
    t = time.time(); n = build()
    print(f"nodes {n.NN} links {n.NLK} gates {n.ngate} signals {n.nsig} lanes {n.NLK*3} build {time.time()-t:.1f}s")
    unreach = (n.cost[n.src_link][:, :, 0] > 1e8).sum()
    print("unreachable src->dest pairs:", unreach, "of", n.ngate ** 2)
    print("link len range", n.llen.min(), n.llen.max(), "kinds", np.bincount(n.lkind))
    # example route west corner -> east corner
    g0, g1 = n.ngate - 4, n.ngate - 2
    for a in range(N_ALT):
        l, path = n.src_link[g0], []
        while l >= 0 and len(path) < 60:
            path.append(int(l)); l = n.nh[l, g1, a]
        print("alt", a, "hops", len(path), "kinds", "".join("LARGEio"[n.lkind[p]] for p in path))
