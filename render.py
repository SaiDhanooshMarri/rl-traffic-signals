# Concepts used: side-by-side controller comparison on the identical random traffic (common random numbers).
"""Video: the same rush hour (same seed) under two controllers side by side. Cars are dots, queues stack back from
the stop line, signals show green/yellow/red per approach, ambulances are red-and-white with a halo.

  python render.py                          # max-pressure (no pre-emption) vs learned, medium traffic
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agents import DECISION, max_pressure, max_pressure_ev, policy_ctrl
from sim import DIRS, TT, Grid

S, M = 150, 60                       # pixels between intersections, margin
OFF = 6                              # lane offset from the road centre line
UP = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}     # where the upstream end of an approach lies
FONT = None


def font(sz):
    try:
        return ImageFont.truetype("arial.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def lane_xy(x, y, d, dist_from_stop):
    """Pixel position on the incoming lane of (x, y) from d, dist_from_stop pixels before the stop line."""
    cx, cy = M + x * S, M + y * S
    ux, uy = UP[d]
    # right-hand traffic: the incoming lane is on the driver's right
    px, py = uy * OFF, -ux * OFF
    stop = 14
    return cx + ux * (stop + dist_from_stop) + px, cy + uy * (stop + dist_from_stop) + py


def draw(g, title, stats):
    n = g.n
    W = H = 2 * M + (n - 1) * S
    im = Image.new("RGB", (W, H + 70), (34, 38, 44))
    dr = ImageDraw.Draw(im)
    for i in range(n):                          # roads
        c = M + i * S
        dr.rectangle([c - 13, 0, c + 13, H], fill=(70, 74, 80))
        dr.rectangle([0, c - 13, W, c + 13], fill=(70, 74, 80))
    for i in range(n):
        c = M + i * S
        for k in range(0, H, 16):
            dr.line([c, k, c, k + 7], fill=(200, 190, 120))
            dr.line([k, c, k + 7, c], fill=(200, 190, 120))
    for x in range(n):
        for y in range(n):
            cx, cy = M + x * S, M + y * S
            dr.rectangle([cx - 13, cy - 13, cx + 13, cy + 13], fill=(80, 84, 90))
    scale = (S - 28) / 200.0
    for (x, y, d), lk in g.links.items():
        for i, v in enumerate(lk.queue):                         # queued: 7.5 m apart from the stop line
            px, py = lane_xy(x, y, d, i * 7.5 * scale)
            if v.ev:
                dr.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(255, 80, 80), width=2)
                dr.rectangle([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 255), outline=(230, 30, 30), width=2)
            else:
                dr.rectangle([px - 2, py - 3, px + 2, py + 3] if d in "NS" else [px - 3, py - 2, px + 3, py + 2], fill=(240, 170, 60))
        for at, v in lk.moving:                                   # driving: by remaining travel time
            dist = max(0.0, at - g.t) / TT * 200 + len(lk.queue) * 7.5 * 0
            px, py = lane_xy(x, y, d, dist * scale)
            if v.ev:
                dr.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(255, 80, 80), width=2)
                dr.rectangle([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 255), outline=(230, 30, 30), width=2)
            else:
                dr.rectangle([px - 3, py - 3, px + 3, py + 3], fill=(120, 190, 255))
        # signal head for this approach
        sx, sy = lane_xy(x, y, d, -4)
        if g.yellow[x][y] > 0:
            col = (250, 210, 40)
        else:
            col = (60, 220, 90) if g.green(x, y, d) else (230, 50, 40)
        dr.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=col)
    f1, f2 = font(17), font(14)
    dr.rectangle([0, H, W, H + 70], fill=(18, 20, 24))
    dr.text((10, H + 6), title, fill=(255, 255, 255), font=f1)
    dr.text((10, H + 30), f"waiting cars {g.waiting():3d}   trips done {len(g.done_delays):4d}", fill=(210, 210, 210), font=f2)
    dr.text((10, H + 49), f"mean car delay {stats['delay']:5.1f} s   ambulance delay {stats['ev_delay']:5.1f} s "
            f"({stats['ev_trips']} trips)", fill=(255, 150, 150), font=f2)
    return np.asarray(im)


def run(ctrls, names, seed=500, demand=0.12, n=3, out="videos/signals_compare.mp4", fps=30, speed=3):
    grids = [Grid(n=n, seed=seed, demand=demand) for _ in ctrls]
    Path(out).parent.mkdir(exist_ok=True)
    w = imageio.get_writer(out, fps=fps, quality=8, macro_block_size=8)
    while grids[0].t < grids[0].horizon:
        for g, c in zip(grids, ctrls):
            if g.t % DECISION == 0:
                g.set_phases(c(g))
            g.step()
        if grids[0].t % speed == 0:
            panels = [draw(g, nm + f"   t = {g.t // 60:02d}:{g.t % 60:02d}", g.stats()) for g, nm in zip(grids, names)]
            gap = np.full((panels[0].shape[0], 8, 3), 10, np.uint8)
            frame = np.concatenate([panels[0], gap, panels[1]], 1)
            h = frame.shape[0] + 40
            top = Image.new("RGB", (frame.shape[1], 40), (10, 12, 14))
            ImageDraw.Draw(top).text((10, 10), f"Same rush hour, two signal controllers ({speed}x speed). Blue: driving, orange: "
                                               f"queued, white/red: ambulance", fill=(230, 230, 230), font=font(15))
            frame = np.concatenate([np.asarray(top), frame], 0)
            w.append_data(frame)
    w.close()
    print("saved", out, [round(g.stats()["delay"], 1) for g in grids], [round(g.stats()["ev_delay"], 1) for g in grids])


if __name__ == "__main__":
    from stable_baselines3 import PPO
    model = PPO.load(Path(__file__).resolve().parent / "runs" / "ppo" / ("final.zip" if "--latest" not in sys.argv else "latest.zip"))
    run([max_pressure, policy_ctrl(model)], ["max-pressure (no ambulance rule)", "learned shared policy"])
