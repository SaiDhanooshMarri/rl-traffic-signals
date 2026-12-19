# Concepts used: point-queue link model with spillback (Vickrey 1969 bottleneck idea), saturation-flow discharge,
# max-pressure signal control (Varaiya 2013), pressure-based reward (Wei et al. 2019, PressLight).
"""A small city grid of signalised intersections, simulated in 1 s steps with NumPy-free plain Python for clarity.

* N x N intersections, 200 m apart. Every intersection has 4 incoming approaches (N, E, S, W).
* A link holds vehicles travelling at free speed (12 m/s) and a FIFO queue at the stop line. Capacity 26 vehicles
  (200 m / 7.5 m); a full downstream link blocks discharge (spillback).
* Two phases: 0 = north-south green, 1 = east-west green, with 3 s of yellow/all-red between them.
  Green discharge: 1 vehicle per 2 s per approach.
* Cars enter at the edges (Poisson, with a morning-peak profile) and go mostly straight, sometimes turn.
* Ambulances spawn every ~2 min at a random edge, cross the grid, and are tracked separately: their delay is
  the travel time minus the free-flow time.
"""
import math
import random

DIRS = "NESW"                       # approach the vehicle comes FROM (N = enters heading south)
STEP = {"N": (0, 1), "S": (0, -1), "E": (-1, 0), "W": (1, 0)}   # (dx, dy) of travel for a vehicle coming from dir
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
LEFT = {"N": "E", "E": "S", "S": "W", "W": "N"}    # coming from N (heading S), a left turn heads E -> arrives from W
L, VFREE, CAP, SAT, YELLOW = 200.0, 12.0, 26, 0.5, 3
TT = L / VFREE


class Veh:
    __slots__ = ("t0", "frm", "ev", "free", "arr")

    def __init__(self, t0, frm, ev=False):
        self.t0, self.frm, self.ev, self.free, self.arr = t0, frm, ev, 0.0, 0.0


class Link:
    """Incoming link of intersection (x, y) from direction d. moving: list of (arrival_time, veh)."""
    __slots__ = ("moving", "queue")

    def __init__(self):
        self.moving, self.queue = [], []

    def count(self):
        return len(self.moving) + len(self.queue)


class Grid:
    def __init__(self, n=3, demand=0.12, ev_every=120, horizon=1800, seed=0, turn=0.2):
        self.n, self.demand, self.ev_every, self.horizon, self.turn = n, demand, ev_every, horizon, turn
        self.rng = random.Random(seed)
        self.reset()

    # ---- state ------------------------------------------------------------------------------------------------
    def reset(self, seed=None):
        if seed is not None:
            self.rng = random.Random(seed)
        n = self.n
        self.t = 0
        self.links = {(x, y, d): Link() for x in range(n) for y in range(n) for d in DIRS}
        self.phase = [[0] * n for _ in range(n)]
        self.target = [[0] * n for _ in range(n)]
        self.yellow = [[0] * n for _ in range(n)]
        self.since = [[0] * n for _ in range(n)]
        self.credit = {k: 0.0 for k in self.links}
        self.done_delays, self.ev_delays, self.ev_stops = [], [], 0
        self.n_in = self.n_out = 0
        self.next_ev = self.rng.uniform(20, self.ev_every)
        return self

    def rate(self):
        """Arrivals per second per edge entry: a morning peak in the middle of the episode."""
        u = self.t / self.horizon
        return self.demand * (0.6 + 0.8 * math.exp(-((u - 0.5) / 0.22) ** 2))

    def entries(self):
        n = self.n
        for i in range(n):
            yield (i, 0, "N"), (i, n - 1, "S"), (0, i, "W"), (n - 1, i, "E")

    # ---- signals ----------------------------------------------------------------------------------------------
    def set_phases(self, acts):
        """acts[x][y] in {0, 1}: requested green phase. A change starts the yellow interval."""
        for x in range(self.n):
            for y in range(self.n):
                a = int(acts[x][y])
                if a != self.target[x][y]:
                    self.target[x][y] = a
                    self.yellow[x][y] = YELLOW
                    self.since[x][y] = 0

    def green(self, x, y, d):
        if self.yellow[x][y] > 0:
            return False
        return (d in "NS") == (self.phase[x][y] == 0)

    # ---- one second -------------------------------------------------------------------------------------------
    def _route_next(self, x, y, d, ev):
        """Where a vehicle leaving intersection (x, y), having come from d, goes next: returns the new incoming
        link key or None if it leaves the grid."""
        r = self.rng.random()
        if r < self.turn / 2:
            d = LEFT[d]                                  # turn: new "from" direction
            d = OPP[d]
        elif r < self.turn:
            d = LEFT[d]
        dx, dy = STEP[d]
        nx, ny = x + dx, y + dy
        if 0 <= nx < self.n and 0 <= ny < self.n:
            return (nx, ny, d)
        return None

    def step(self):
        rng, t = self.rng, self.t
        # spawn cars at the edges
        lam = self.rate()
        for group in self.entries():
            for key in group:
                if rng.random() < lam and self.links[key].count() < CAP:
                    self.links[key].moving.append((t + TT, Veh(t, key[2])))
                    self.n_in += 1
        if t >= self.next_ev:
            keys = [k for g in self.entries() for k in g]
            key = rng.choice(keys)
            if self.links[key].count() < CAP:
                v = Veh(t, key[2], ev=True)
                self.links[key].moving.append((t + TT, v))
            self.next_ev = t + rng.uniform(0.6, 1.4) * self.ev_every
        # moving -> queue
        for lk in self.links.values():
            if lk.moving and lk.moving[0][0] <= t:
                keep = []
                for at, v in lk.moving:
                    (lk.queue.append(v) if at <= t else keep.append((at, v)))
                lk.moving = keep
        # discharge on green
        for (x, y, d), lk in self.links.items():
            if not lk.queue or not self.green(x, y, d):
                self.credit[(x, y, d)] = 0.0
                continue
            self.credit[(x, y, d)] += SAT
            while self.credit[(x, y, d)] >= 1.0 and lk.queue:
                v = lk.queue[0]
                v.free += TT + 1.0 / SAT
                nxt = self._route_next(x, y, d, v.ev)
                if nxt is not None and self.links[nxt].count() >= CAP:
                    self.credit[(x, y, d)] = 0.0          # spillback: blocked
                    break
                lk.queue.pop(0)
                self.credit[(x, y, d)] -= 1.0
                if nxt is None:
                    delay = (t + 1) - v.t0 - v.free
                    (self.ev_delays if v.ev else self.done_delays).append(delay)
                    self.n_out += 1
                else:
                    self.links[nxt].moving.append((t + 1 + TT, v))
        # signal clocks
        for x in range(self.n):
            for y in range(self.n):
                if self.yellow[x][y] > 0:
                    self.yellow[x][y] -= 1
                    if self.yellow[x][y] == 0:
                        self.phase[x][y] = self.target[x][y]
                self.since[x][y] += 1
        self.ev_stops += sum(1 for lk in self.links.values() for v in lk.queue if v.ev)
        self.t += 1

    # ---- observations / metrics -------------------------------------------------------------------------------
    def queue(self, x, y, d):
        return len(self.links[(x, y, d)].queue)

    def downstream_load(self, x, y, d):
        """Occupancy of the link a straight-through vehicle from d enters (0 if it leaves the grid)."""
        dx, dy = STEP[d]
        k = (x + dx, y + dy, d)
        return self.links[k].count() if k in self.links else 0

    def ev_near(self, x, y, d):
        """1 when an ambulance waits at the stop line, falling to 0 as it is a full link away; 0 if none."""
        lk = self.links[(x, y, d)]
        best = 0.0
        if any(v.ev for v in lk.queue):
            best = 1.0
        for at, v in lk.moving:
            if v.ev:
                best = max(best, 1.0 - max(0.0, at - self.t) / TT * 0.9)
        return best

    def pressure(self, x, y, phase):
        ds = "NS" if phase == 0 else "EW"
        return sum(self.queue(x, y, d) - self.downstream_load(x, y, d) for d in ds)

    def waiting(self):
        return sum(len(lk.queue) for lk in self.links.values())

    def stats(self):
        """Mean delay of finished trips; vehicles still in the network count with their delay so far."""
        open_d = []
        for lk in self.links.values():
            for v in lk.queue:
                if not v.ev:
                    open_d.append(self.t - v.t0 - v.free - TT)
        all_d = self.done_delays + [max(0.0, d) for d in open_d]
        return dict(delay=sum(all_d) / max(1, len(all_d)), trips=len(self.done_delays),
                    ev_delay=sum(self.ev_delays) / max(1, len(self.ev_delays)), ev_trips=len(self.ev_delays),
                    ev_max=max(self.ev_delays) if self.ev_delays else 0.0, waiting=self.waiting())
