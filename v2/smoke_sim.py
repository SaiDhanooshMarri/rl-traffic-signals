"""Smoke test: one simulated hour with fixed-time / max-pressure / max-pressure+corridor, then speed test."""
import sys, time
import jax, jax.numpy as jnp
import numpy as np
import net, sim, controllers as C

scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
nenv = int(sys.argv[2]) if len(sys.argv) > 2 else 64
n = net.build(); st = C.add_static(sim.Static(n))


_cache = {}
def run(ctrl, seeds, T=sim.EP_LEN // sim.DEC):
    if (ctrl, T) in _cache:
        return _cache[(ctrl, T)](jax.vmap(jax.random.PRNGKey)(jnp.array(seeds)))
    def one(key):
        s = sim.reset(st, key, scale)
        def body(s, _):
            s = sim.decision(st, s, ctrl(st, s))
            return s, jnp.array([s.cnt[:-1].sum(), s.backlog.sum()])
        s, tr = jax.lax.scan(body, s, None, length=T)
        return s.stats, tr, s.cnt[:-1].sum(), s.dly.sum()
    _cache[(ctrl, T)] = jax.jit(jax.vmap(one))
    return _cache[(ctrl, T)](jax.vmap(jax.random.PRNGKey)(jnp.array(seeds)))


names = dict(zip(sim.STAT_NAMES, range(len(sim.STAT_NAMES))))
for nm, ctrl in [("fixed", C.fixed_time), ("maxp", C.max_pressure), ("maxp+corr", C.with_corridor(C.max_pressure))]:
    t0 = time.time()
    stats, tr, inn, dl = jax.block_until_ready(run(ctrl, [1, 2]))
    stats = np.asarray(stats); tr = np.asarray(tr)
    for e in range(2):
        S = dict(zip(sim.STAT_NAMES, stats[e]))
        veh = S["spawned"] + S["amb_spawned"]
        print(f"{nm:10s} seed{e} spawned {veh:.0f} exits {S['exits']:.0f} in-net {int(inn[e])} backlog_end {tr[e,-1,1]:.0f} "
              f"delay/veh {(S['delay']+S['backlog_delay'])/max(veh,1):.1f}s stops/veh {S['stops']/max(veh,1):.2f} "
              f"amb {S['amb_exits']:.0f}/{S['amb_spawned']:.0f} amb_delay {S['amb_delay']/max(S['amb_exits'],1):.1f}s spill {S['spill']:.0f} "
              f"peak in-net {tr[e,:,0].max():.0f}  ({time.time()-t0:.0f}s)")
# throughput test
t0 = time.time()
stats, *_ = jax.block_until_ready(run(C.max_pressure, list(range(nenv)), T=60))
t1 = time.time()
stats, *_ = jax.block_until_ready(run(C.max_pressure, list(range(100, 100 + nenv)), T=60))
print(f"speed: {nenv} envs x 300 s in {time.time()-t1:.2f}s -> {nenv*300/(time.time()-t1):.0f} env-steps/s (compile+run {t1-t0:.1f}s)")
