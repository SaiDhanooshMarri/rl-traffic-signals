"""Do the results depend on the training seed? Three policies trained from different seeds, tested on the same rush hours.
Writes results/training_seeds.json and prints a table. The range is over 3 policies; no interval is claimed from 3 values."""
import json
import numpy as np

K = "rl_det+cam"
out = {}
for t, name in (("06", "Normal"), ("072", "Heavy")):
    base = json.load(open(f"results/eval_v2_final{t}.json"))
    pol = [base] + [json.load(open(f"results/eval_v2_s{s}_{t}.json")) for s in (1, 2)]
    for m in ("mean_delay_s", "amb_delay_s"):
        g = lambda r, k: np.array(r[k]["per_seed"][m])
        v = [float(g(r, K).mean()) for r in pol]
        b, c = g(base, "maxp_t"), g(base, "maxp_t+cam")
        out[f"{name} {m}"] = dict(policies=v, mean=float(np.mean(v)), max_pressure=float(b.mean()), max_pressure_corridor=float(c.mean()),
                                  hours_better=[int((g(r, K) < b).sum()) for r in pol], hours_better_than_corridor=[int((g(r, K) < c).sum()) for r in pol],
                                  cut_pct=[float(100 * (1 - x / b.mean())) for x in v])
json.dump(out, open("results/training_seeds.json", "w"), indent=1)
for k, d in out.items():
    print(k, "| policies", [round(x, 1) for x in d["policies"]], "mean", round(d["mean"], 1), "| maxp", round(d["max_pressure"], 1), "| +corr", round(d["max_pressure_corridor"], 1),
          "| better hrs", d["hours_better"], d["hours_better_than_corridor"], "| cut %", [round(x) for x in d["cut_pct"]])
