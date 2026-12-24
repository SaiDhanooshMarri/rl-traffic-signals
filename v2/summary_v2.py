"""Final table from results/eval_v2_final06.json and eval_v2_final072.json, with paired differences between controllers on
the same rush hours (mean and 95 % interval, Student t). Writes results/final_table.md and .json."""
import json
import numpy as np

T975 = {15: 2.131}
ORDER = [("fixed_t", "Fixed-time, tuned"), ("maxp_t", "Max-pressure, tuned"), ("maxp_t+true", "Max-pressure + corridor, exact positions"), ("maxp_t+cam", "Max-pressure + corridor, camera-triggered"),
         ("mpc", "MPC with learned forecast (not tuned)"), ("rl_gt", "Learned policy, true counts"), ("rl_gt+true", "Learned, true counts + corridor, exact positions"),
         ("rl_det", "Learned policy + cameras"), ("rl_det+true", "Learned + cameras + corridor, exact positions"), ("rl_det+cam", "**Learned + cameras + corridor, camera-triggered**")]
PAIRS = [("rl_det+cam", "maxp_t"), ("rl_det+cam", "maxp_t+cam"), ("rl_det+cam", "mpc"), ("rl_det+cam", "rl_det"), ("rl_det+cam", "rl_det+true"), ("rl_det", "rl_gt"), ("maxp_t+cam", "maxp_t"), ("maxp_t+cam", "maxp_t+true")]
R = {s: json.load(open(f"results/eval_v2_final{t}.json")) for s, t in ((0.6, "06"), (0.72, "072"))}
val = lambda s, k, m: np.array(R[s][k]["per_seed"][m])
out, js = [], {}
for s, nm in ((0.6, "Normal demand (0.6)"), (0.72, "Heavy demand (0.72)")):
    out += [f"**{nm}**, 16 unseen rush hours (seeds 10000-10015), mean ± standard deviation between hours", "",
            "| Controller | Delay (s/vehicle) | Stops/vehicle | Trips/h | Spillback (lane-min) | Ambulance delay (s) |", "|---|---|---|---|---|---|"]
    for k, lab in ORDER:
        f = lambda m, p: f"{val(s, k, m).mean():.{p}f} ± {val(s, k, m).std(ddof=1):.{p}f}"
        out.append(f"| {lab} | {f('mean_delay_s', 1)} | {f('stops_per_veh', 2)} | {f('throughput_veh_h', 0)} | {f('spillback_lane_min', 0)} | {f('amb_delay_s', 1)} |")
    out.append("")
out += ["**Paired differences** (first minus second, same hours; mean [95 % interval], hours where the first is better)", "",
        "| Comparison | Demand | Delay (s/vehicle) | better in | Ambulance delay (s) | better in |", "|---|---|---|---|---|---|"]
L = {k: v.replace("**", "") for k, v in ORDER}
for a, b in PAIRS:
    for s in R:
        c = []
        for m in ("mean_delay_s", "amb_delay_s"):
            d = val(s, a, m) - val(s, b, m); h = T975[len(d) - 1] * d.std(ddof=1) / len(d) ** 0.5
            js[f"{a} - {b} @{s} {m}"] = dict(mean=d.mean(), lo=d.mean() - h, hi=d.mean() + h, better=int((d < 0).sum()), n=len(d))
            c += [f"{d.mean():+.1f} [{d.mean() - h:+.1f}, {d.mean() + h:+.1f}]", f"{(d < 0).sum()}/{len(d)}"]
        out.append(f"| {L[a]} vs {L[b]} | {s} | " + " | ".join(c) + " |")
open("results/final_table.md", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); json.dump(js, open("results/final_table.json", "w"), indent=1)
print("\n".join(out))
