"""1920x1080 video of the v2 city, drawn entirely by this file (no third-party images): top-down view with vehicle sprites,
lane markings, a flyover, signal heads, queue colours, forecast arrows, camera detections and the ambulance corridor.

Font: Inter (SIL Open Font License), falling back to DejaVu Sans. Run on a machine with those fonts and ffmpeg.
Usage: python render.py --scene 3_centre   (one scene per process; bash render_all.sh runs all and joins them)
"""
import argparse, json, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import imageio.v2 as imageio
import net as netmod

W, H = 1920, 1080
MW = 1440                        # main view width
FONTS = {False: ("/usr/share/fonts/opentype/inter/Inter-Regular.otf", "DejaVuSans.ttf"), True: ("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", "DejaVuSans-Bold.ttf")}
_fonts = {}
CLS_LEN = [4.6, 12.0, 12.0, 6.2]; CLS_W = [1.85, 2.5, 2.55, 2.1]
CAR_COLS = [(235, 235, 238), (25, 25, 30), (140, 143, 150), (170, 25, 30), (30, 60, 140), (200, 200, 205),
            (60, 75, 80), (150, 110, 50), (40, 100, 60), (230, 190, 30), (90, 30, 60), (20, 110, 150)]


def font(sz, bold=False):
    if (sz, bold) not in _fonts:
        for f in FONTS[bold]:
            try:
                _fonts[sz, bold] = ImageFont.truetype(f, sz); break
            except OSError:
                pass
        else:
            raise SystemExit("no usable font found: install Inter or DejaVu Sans")
    return _fonts[sz, bold]


# ------------------------------------------------------------------ vehicle sprites (drawn here, top view, facing +x)
SS = 4   # supersampling


def _sprite(cls, col, ppm, brake=False, flash=0):
    L, Wd = CLS_LEN[cls], CLS_W[cls]
    k = ppm * SS
    pw, ph = int(L * k) + 2 * SS * 3, int(Wd * k) + 2 * SS * 3
    im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    ox, oy = SS * 3, SS * 3
    X = lambda m: ox + (L - m) * k        # m metres from the front (front at right side)
    Y = lambda m: oy + m * k               # m metres from the left edge
    r = max(1, int(0.35 * k))
    dark = lambda c, f: tuple(int(v * f) for v in c[:3])
    if cls == 0:   # car
        d.rounded_rectangle([X(L), Y(0), X(0), Y(Wd)], radius=int(0.55 * k), fill=col, outline=dark(col, 0.55), width=max(1, SS))
        d.polygon([(X(0.95), Y(0.15)), (X(1.75), Y(0.25)), (X(1.75), Y(Wd - 0.25)), (X(0.95), Y(Wd - 0.15))], fill=(28, 36, 48))
        d.polygon([(X(L - 0.55), Y(0.25)), (X(L - 1.05), Y(0.3)), (X(L - 1.05), Y(Wd - 0.3)), (X(L - 0.55), Y(Wd - 0.25))], fill=(30, 38, 50))
        d.rectangle([X(L - 1.1), Y(0.3), X(1.8), Y(Wd - 0.3)], fill=tuple(min(255, int(v * 1.08 + 8)) for v in col[:3]))
        d.line([X(1.75), Y(0.12), X(L - 1.05), Y(0.12)], fill=(30, 38, 50), width=max(1, SS))
        d.line([X(1.75), Y(Wd - 0.12), X(L - 1.05), Y(Wd - 0.12)], fill=(30, 38, 50), width=max(1, SS))
        for yy in (0.0, Wd):
            d.ellipse([X(1.45), Y(yy) - 0.12 * k, X(1.25), Y(yy) + 0.12 * k], fill=dark(col, 0.7))
        hl = (255, 250, 210); tl = (255, 40, 40) if brake else (150, 20, 20)
        d.rectangle([X(0.12), Y(0.15), X(0.0), Y(0.5)], fill=hl); d.rectangle([X(0.12), Y(Wd - 0.5), X(0.0), Y(Wd - 0.15)], fill=hl)
        d.rectangle([X(L), Y(0.15), X(L - 0.12), Y(0.5)], fill=tl); d.rectangle([X(L), Y(Wd - 0.5), X(L - 0.12), Y(Wd - 0.15)], fill=tl)
    elif cls == 1:  # truck: cab + trailer
        cab = col
        d.rounded_rectangle([X(2.4), Y(0.05), X(0), Y(Wd - 0.05)], radius=int(0.3 * k), fill=cab, outline=dark(cab, 0.5), width=SS)
        d.rectangle([X(0.75), Y(0.2), X(0.35), Y(Wd - 0.2)], fill=(28, 36, 48))
        d.rectangle([X(2.2), Y(0.4), X(1.2), Y(Wd - 0.4)], fill=dark(cab, 0.85))
        d.rectangle([X(L), Y(0), X(2.7), Y(Wd)], fill=(218, 218, 214), outline=(120, 120, 120), width=SS)
        for m in np.arange(3.6, L, 1.2):
            d.line([X(m), Y(0.1), X(m), Y(Wd - 0.1)], fill=(185, 185, 182), width=max(1, SS // 2))
        tl = (255, 40, 40) if brake else (150, 20, 20)
        d.rectangle([X(L), Y(0.1), X(L - 0.15), Y(0.5)], fill=tl); d.rectangle([X(L), Y(Wd - 0.5), X(L - 0.15), Y(Wd - 0.1)], fill=tl)
    elif cls == 2:  # bus
        d.rounded_rectangle([X(L), Y(0), X(0), Y(Wd)], radius=int(0.4 * k), fill=col, outline=dark(col, 0.5), width=SS)
        d.rectangle([X(0.7), Y(0.15), X(0.1), Y(Wd - 0.15)], fill=(28, 36, 48))
        d.rectangle([X(L - 0.4), Y(0.05), X(1.0), Y(0.35)], fill=(35, 45, 60)); d.rectangle([X(L - 0.4), Y(Wd - 0.35), X(1.0), Y(Wd - 0.05)], fill=(35, 45, 60))
        for a0 in (3.0, 7.0):
            d.rectangle([X(a0 + 1.6), Y(0.6), X(a0), Y(Wd - 0.6)], fill=(200, 202, 205), outline=(150, 150, 150), width=max(1, SS // 2))
        d.rectangle([X(L - 0.6), Y(0.8), X(L - 1.4), Y(Wd - 0.8)], fill=(120, 120, 125))
    else:           # ambulance
        wh = (246, 246, 246)
        d.rounded_rectangle([X(L), Y(0), X(0), Y(Wd)], radius=int(0.35 * k), fill=wh, outline=(150, 150, 150), width=SS)
        d.polygon([(X(0.8), Y(0.15)), (X(1.45), Y(0.22)), (X(1.45), Y(Wd - 0.22)), (X(0.8), Y(Wd - 0.15))], fill=(28, 36, 48))
        d.rectangle([X(2.0), Y(0.2), X(1.6), Y(Wd / 2)], fill=(255, 40, 40) if flash else (40, 80, 255))
        d.rectangle([X(2.0), Y(Wd / 2), X(1.6), Y(Wd - 0.2)], fill=(40, 80, 255) if flash else (255, 40, 40))
        d.rectangle([X(L - 0.3), Y(0), X(L - 0.9), Y(Wd)], fill=(220, 30, 30))
        cx, cy = X(3.9), Y(Wd / 2)
        d.rectangle([cx - 0.75 * k, cy - 0.22 * k, cx + 0.75 * k, cy + 0.22 * k], fill=(220, 30, 30))
        d.rectangle([cx - 0.22 * k, cy - 0.75 * k, cx + 0.22 * k, cy + 0.75 * k], fill=(220, 30, 30))
    im = im.resize((max(2, pw // SS), max(2, ph // SS)), Image.LANCZOS)
    return im


class Sprites:
    def __init__(self):
        self.cache = {}

    def get(self, cls, colid, ppm, ang, brake, flash):
        ab = int(round(math.degrees(ang) / 2.0)) % 180
        key = (cls, colid if cls in (0, 1, 2) else 0, round(ppm, 1), ab, bool(brake) and cls != 2, flash if cls == 3 else 0)
        sp = self.cache.get(key)
        if sp is None:
            if cls == 2:
                col = (235, 185, 30) if colid % 2 == 0 else (30, 110, 180)
            else:
                col = CAR_COLS[colid % len(CAR_COLS)]
            base = _sprite(cls, col, ppm, brake, flash)
            sp = base.rotate(ab * 2.0, resample=Image.BICUBIC, expand=True)
            sh = Image.new("RGBA", sp.size, (0, 0, 0, 0)); sh.putalpha(sp.getchannel("A").point(lambda a: int(a * 0.45)))
            sp = (sp, sh)
            if len(self.cache) > 30000:
                self.cache.clear()
            self.cache[key] = sp
        return sp


# ------------------------------------------------------------------ city geometry
class City:
    def __init__(self):
        self.n = n = netmod.build()
        rng = np.random.default_rng(3)
        # building footprints inside grid blocks + parks
        self.blocks = []
        B = netmod.BLOCK
        for i in range(-1, netmod.G):
            for j in range(-1, netmod.G):
                x0, y0 = i * B + 16, j * B + 16; x1, y1 = (i + 1) * B - 16, (j + 1) * B - 16
                if not (-1 <= i < netmod.G and -1 <= j < netmod.G):
                    continue
                if abs(x0 + B / 2 - 700) > 1000 or abs(y0 + B / 2 - 700) > 1000:
                    continue
                if 600 < y0 + 84 < 800 and False:
                    pass
                kind = "park" if rng.random() < 0.12 else "built"
                self.blocks.append(("lot", (x0, y0, x1, y1), kind))
                if kind == "park":
                    for _ in range(26):
                        self.blocks.append(("tree", (rng.uniform(x0 + 8, x1 - 8), rng.uniform(y0 + 8, y1 - 8), rng.uniform(4, 8)), None))
                    continue
                cw = (x1 - x0 - 12) / 3; used = np.zeros((3, 3), bool)
                for a in range(3):
                    for b in range(3):
                        if used[a, b]:
                            continue
                        wa = 2 if a < 2 and not used[a + 1, b] and rng.random() < 0.3 else 1
                        used[a:a + wa, b] = True; cx0, cy0 = x0 + 6 + a * cw, y0 + 6 + b * cw; q = rng.random()
                        if q < 0.12:
                            self.blocks.append(("parking", (cx0 + 3, cy0 + 3, cx0 + wa * cw - 3, cy0 + cw - 3), None)); continue
                        if q < 0.24:
                            self.blocks.append(("green", (cx0 + 3, cy0 + 3, cx0 + wa * cw - 3, cy0 + cw - 3), None))
                            for _ in range(5 * wa):
                                self.blocks.append(("tree", (rng.uniform(cx0 + 9, cx0 + wa * cw - 9), rng.uniform(cy0 + 9, cy0 + cw - 9), rng.uniform(3.5, 6)), None))
                            continue
                        m = rng.uniform(3, 9, 4); shade = int(rng.uniform(150, 212))
                        roof = [(shade, shade, shade + 6), (176, 118, 96), (shade - 8, shade - 6, shade - 18), (128, 138, 152)][rng.integers(0, 4)]
                        self.blocks.append(("bld", (cx0 + m[0], cy0 + m[1], cx0 + wa * cw - m[2], cy0 + cw - m[3]), roof))
                for q in np.arange(x0 + 10, x1 - 6, 24):                      # street trees
                    for yy in (y0 + 2.5, y1 - 2.5):
                        self.blocks.append(("tree", (q, yy, 2.6), None))
        for _ in range(500):
            x, y = rng.uniform(-700, 2100, 2)
            if -380 < x < 1780 and -380 < y < 1780 and not (-320 < x < 1720 and -320 < y < 1720):
                continue
            if -40 < x < 1440 and -40 < y < 1440:
                continue
            self.blocks.append(("tree", (x, y, rng.uniform(5, 10)), None))
        # one road per link pair
        self.roads = []
        seen = set()
        for l in range(n.NLK):
            r = n.reverse[l]
            if (r, l) in seen:
                continue
            seen.add((l, r))
            self.roads.append((l, r))

    def lane_xy(self, link, lane, pos):
        return netmod.lane_xy(self.n, link, lane, pos)


class View:
    def __init__(self, cx, cy, z, w=MW, h=H):
        self.cx, self.cy, self.z, self.w, self.h = cx, cy, z, w, h

    def p(self, x, y):
        return ((np.asarray(x) - self.cx) * self.z + self.w / 2, self.h / 2 - (np.asarray(y) - self.cy) * self.z)

    def vis(self, x, y, m=60):
        sx, sy = self.p(x, y)
        return (sx > -m * self.z) & (sx < self.w + m * self.z) & (sy > -m * self.z) & (sy < self.h + m * self.z)


def road_width(n, l):
    return (n.lnl[l] + n.lnl[n.reverse[l]]) * netmod.LANE_W + 1.2


def draw_static(city, v, elevated_layer=False):
    """Ground, blocks, roads, markings for view v. Returns RGB image."""
    n = city.n
    img = Image.new("RGB", (v.w, v.h), (118, 140, 96)); d = ImageDraw.Draw(img, "RGBA")
    z = v.z
    # urban ground inside the ring
    a = v.p(-330, 1730); b = v.p(1730, -330)
    d.rectangle([a[0], a[1], b[0], b[1]], fill=(176, 172, 160))
    for kind, g, c in city.blocks:
        if kind == "lot":
            p0 = v.p(g[0], g[3]); p1 = v.p(g[2], g[1])
            d.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(198, 194, 182) if c == "built" else (120, 160, 100))
    for kind, g, c in city.blocks:
        if kind == "bld":
            p0 = v.p(g[0], g[3]); p1 = v.p(g[2], g[1])
            if p1[0] < 0 or p0[0] > v.w or p1[1] < 0 or p0[1] > v.h:
                continue
            sh = 6 * z
            d.rectangle([p0[0] + sh, p0[1] + sh, p1[0] + sh, p1[1] + sh], fill=(0, 0, 0, 60))
            d.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=c, outline=tuple(int(x * 0.8) for x in c))
            if z > 1.5:
                dk, lt = (tuple(min(255, int(x * f)) for x in c) for f in (0.88, 1.07)); w_, h_ = g[2] - g[0], g[3] - g[1]
                d.rectangle([p0[0] + 1.2 * z, p0[1] + 1.2 * z, p1[0] - 1.2 * z, p1[1] - 1.2 * z], fill=lt, outline=dk, width=max(1, int(0.3 * z)))
                for u_, v_, a_, b_ in ((0.2, 0.25, 5, 3.5), (0.62, 0.3, 3.5, 3.5), (0.35, 0.68, 7, 3)):      # roof units with a small shadow
                    q0 = v.p(g[0] + u_ * w_, g[3] - v_ * h_); q = (q0[0], q0[1], q0[0] + a_ * z, q0[1] + b_ * z)
                    d.rectangle([q[0] + z, q[1] + z, q[2] + z, q[3] + z], fill=(0, 0, 0, 60)); d.rectangle(q, fill=dk, outline=tuple(int(x * 0.7) for x in c))
        elif kind == "green":
            p0 = v.p(g[0], g[3]); p1 = v.p(g[2], g[1]); d.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(132, 166, 106))
        elif kind == "parking":
            p0 = v.p(g[0], g[3]); p1 = v.p(g[2], g[1]); d.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(112, 114, 118))
            if z > 1.5:
                for yy, hh in ((g[1] + 2, 5), (g[3] - 7, 5)):
                    for xx in np.arange(g[0] + 3, g[2] - 2, 2.8):
                        d.line([v.p(xx, yy), v.p(xx, yy + hh)], fill=(225, 225, 225), width=max(1, int(0.12 * z)))
        elif kind == "tree":
            p = v.p(g[0], g[1]); r = g[2] * z
            d.ellipse([p[0] - r + 2 * z, p[1] - r + 2 * z, p[0] + r + 2 * z, p[1] + r + 2 * z], fill=(0, 0, 0, 55))
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(58, 110, 52), outline=(40, 80, 38))
    for layer in (False, True):
        for (l, r) in city.roads:
            if bool(n.lelev[l]) != layer:
                continue
            _road(d, n, v, l, r, layer)
        if not layer:
            for s in range(n.NN):
                if n.nkind[s] == 2:
                    continue
                p = v.p(*n.xy[s])
                wmax = max([road_width(n, l) for l in np.where((n.la == s) & ~n.lelev)[0]] + [8])
                rr = wmax / 2 * z if n.nkind[s] == 0 else wmax / 2 * z * 0.95
                if n.nkind[s] == 0:
                    rr = netmod.SETBACK * z
                d.rectangle([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr], fill=(66, 68, 72)) if n.nkind[s] == 0 else \
                    d.ellipse([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr], fill=(66, 68, 72))
            if z > 1.2:
                _crossings(d, n, v)
    return img


def _road(d, n, v, l, r, elev):
    z = v.z
    a, b = n.xy[n.la[l]], n.xy[n.lb[l]]
    if not (v.vis(*a, m=400) or v.vis(*b, m=400)):
        return
    wdt = road_width(n, l)
    dirv = n.ldir[l]; right = np.array([dirv[1], -dirv[0]])

    def quad(o0, o1, s0=0.0, s1=0.0, off=np.zeros(2)):
        pa = a + dirv * s0 + off; pb = b - dirv * s1 + off
        pts = [pa + right * o0, pb + right * o0, pb + right * o1, pa + right * o1]
        return [tuple(v.p(*p)) for p in pts]
    half = wdt / 2
    if elev:
        d.polygon(quad(-half, half, off=np.array([9.0, -9.0])), fill=(0, 0, 0, 80))
        d.polygon(quad(-half - 0.8, half + 0.8), fill=(150, 150, 146))
        d.polygon(quad(-half, half), fill=(88, 90, 95))
    else:
        d.polygon(quad(-half - 2.5, half + 2.5), fill=(150, 148, 142))      # kerb / sidewalk
        d.polygon(quad(-half, half), fill=(70, 72, 76))
    if z < 0.9:
        return
    lw = max(1, int(0.15 * z))
    sa = n.setback_a[l]; sb = n.setback_b[l]
    for side, link in ((1, l), (-1, r)):
        nl = n.lnl[link]
        for kk in range(1, nl):
            off = side * (0.6 + kk * netmod.LANE_W)
            p0 = a + right * off + dirv * (sa if side == 1 else sb); p1 = b + right * off - dirv * (sb if side == 1 else sa)
            L = np.linalg.norm(p1 - p0); nd = int(L // 9)
            for q in range(nd):
                s0 = q * 9.0; s1 = s0 + 3.0
                d.line([v.p(*(p0 + dirv * s0)), v.p(*(p0 + dirv * s1))], fill=(235, 235, 235), width=lw)
        eo = side * (0.6 + nl * netmod.LANE_W)
        d.line([v.p(*(a + right * eo)), v.p(*(b + right * eo))], fill=(225, 225, 225), width=lw)
    for o in (-0.18, 0.18):
        d.line([v.p(*(a + right * o + dirv * sa)), v.p(*(b + right * o - dirv * sb))], fill=(230, 185, 40), width=lw)


def _crossings(d, n, v):
    z = v.z
    for l in range(n.NLK):
        if n.lsig[l] < 0 or n.lelev[l]:
            continue
        b = n.xy[n.lb[l]]
        if not v.vis(*b, m=40):
            continue
        dirv = n.ldir[l]; right = np.array([dirv[1], -dirv[0]])
        sl = b - dirv * netmod.SETBACK
        w_in = 0.6 + n.lnl[l] * netmod.LANE_W
        d.line([v.p(*(sl + right * 0.2)), v.p(*(sl + right * w_in))], fill=(245, 245, 245), width=max(1, int(0.45 * z)))
        # zebra crossing just inside the box
        cw = b - dirv * (netmod.SETBACK - 2.2)
        w_out = 0.6 + n.lnl[n.reverse[l]] * netmod.LANE_W
        for o in np.arange(-w_out, w_in, 1.2):
            p0 = cw + right * o
            d.line([v.p(*(p0 - dirv * 1.6)), v.p(*(p0 + dirv * 1.6))], fill=(232, 232, 232), width=max(1, int(0.55 * z)))


# ------------------------------------------------------------------ recordings and smooth motion
class Rec:
    """One recorded hour. Vehicles get a continuous path (lane, junction curve, lane) and a smoothed distance along it, so
    they glide through junctions instead of hopping once per simulator second. Smoothing window: +-2 s."""
    def __init__(self, path, city, t0=0, t1=3600):
        z = np.load(path); self.d = {k: z[k] for k in z.files}; self.n = n = city.n
        sn = lambda k: self.d["snaps_" + k].reshape((-1,) + self.d["snaps_" + k].shape[2:])
        self.s = {k[6:]: sn(k[6:]) for k in self.d if k.startswith("snaps_")}
        self.T = self.s["lane"].shape[0]
        a, b = max(0, int(t0) - 8), min(self.T, int(t1) + 8)
        ln = self.s["lane"][a:b].astype(int); tt, col = np.nonzero(ln < n.NLK * 3)
        lane = ln[tt, col]; vid = self.s["vid"][a:b][tt, col].astype(int); pos = self.s["pos"][a:b][tt, col].astype(float)
        cls = self.s["cls"][a:b][tt, col]; vel = self.s["vel"][a:b][tt, col].astype(float); tt = tt + a
        o = np.lexsort((tt, vid)); lane, vid, pos, cls, vel, tt = (x[o] for x in (lane, vid, pos, cls, vel, tt))
        newv = np.r_[True, vid[1:] != vid[:-1]]; newl = newv | np.r_[True, lane[1:] // 3 != lane[:-1] // 3]
        run = np.cumsum(newl) - 1; first = np.nonzero(newl)[0]
        rl = lane[first]; rv = vid[first]; R = len(first); L = n.llen[rl // 3].astype(float)
        # curve joining run r to run r+1 of the same vehicle
        nxt = np.r_[rv[1:] == rv[:-1], False]; j = np.minimum(np.arange(R) + 1, R - 1)
        P0 = netmod.lane_xy(n, rl // 3, rl % 3, L); P1 = netmod.lane_xy(n, rl[j] // 3, rl[j] % 3, np.zeros(R))
        chord = np.hypot(*(P1 - P0).T); self.curve = nxt & (chord > 9.0)          # shorter gaps are blended as a lane shift
        H0, H1 = n.ldir[rl // 3], n.ldir[rl[j] // 3]; hd = 0.39 * chord[:, None]
        u = np.linspace(0, 1, 17)[:, None, None]
        B = (1 - u) ** 3 * P0 + 3 * (1 - u) ** 2 * u * (P0 + H0 * hd) + 3 * (1 - u) * u ** 2 * (P1 - H1 * hd) + u ** 3 * P1
        g = np.where(self.curve, np.hypot(*np.moveaxis(np.diff(B, axis=0), -1, 0)).sum(0), 0.0)
        start = np.zeros(R); acc = 0.0
        for r in range(1, R):
            acc = acc + L[r - 1] + g[r - 1] if rv[r] == rv[r - 1] else 0.0
            start[r] = acc
        self.run = dict(lane=rl, vid=rv, start=start, L=L, g=g, P0=P0, P1=P1, H0=H0, H1=H1, chord=chord, nxt=nxt)
        D = start[run] + pos
        # smooth distance over +-2 s inside each vehicle, continuing at constant speed past either end
        w = np.array([1, 2, 3, 2, 1]) / 9.0; Ds = np.zeros_like(D); N = len(D); i = np.arange(N)
        grp = np.cumsum(newv) - 1; f0 = np.nonzero(newv)[0]; lo = f0[grp]; hi = np.r_[f0[1:], N][grp] - 1
        for k, wk in zip(range(-2, 3), w):
            q = np.clip(i + k, lo, hi); Ds += wk * (D[q] + (i + k - q) * vel[q])
        sp = 0.5 * (Ds[np.minimum(i + 1, hi)] - Ds[np.maximum(i - 1, lo)]) * np.where((i > lo) & (i < hi), 1.0, 2.0)
        self.e = dict(run=run, D=Ds, sp=np.maximum(sp, 0), vid=vid, cls=cls, vel=vel, lane=lane, pos=pos, last=i == hi)
        self.at = [np.zeros(0, int)] * self.T
        ot = np.argsort(tt, kind="stable"); cuts = np.searchsorted(tt[ot], np.arange(a, b + 1))
        for k in range(a, b):
            self.at[k] = ot[cuts[k - a]:cuts[k - a + 1]]

    def dec(self, t):
        return int(np.clip(int(t) // 5, 0, self.d["phase"].shape[0] - 1))

    def sec(self, t):
        return int(np.clip(math.floor(t) - 1, 0, self.T - 1))      # snapshot i shows second i + 1

    def xy(self, r, D):
        """World position and heading at distance D, starting the search from run r."""
        R = self.run; r = r.copy()
        for _ in range(2):
            back = (D < R["start"][r]) & (r > 0); back &= R["vid"][r - 1] == R["vid"][r]
            r = np.where(back, r - 1, r)
        for _ in range(3):
            fw = R["nxt"][r] & (D >= R["start"][r] + R["L"][r] + R["g"][r]); r = np.where(fw, r + 1, r)
        s = D - R["start"][r]; ln = R["lane"][r]; n = self.n
        xy = netmod.lane_xy(n, ln // 3, ln % 3, s); dv = n.ldir[ln // 3].astype(float).copy()
        pr = np.maximum(r - 1, 0); shift = (r > 0) & (R["vid"][pr] == R["vid"][r]) & ~self.curve[pr] & R["nxt"][pr] & (s < 40)
        if shift.any():
            q = pr[shift]; f = np.clip(s[shift] / 40.0, 0, 1); f = (f * f * (3 - 2 * f))[:, None]
            xy[shift] += (R["P0"][q] - R["P1"][q]) * (1 - f)
            f2 = np.clip(s[shift] / 15.0, 0, 1)[:, None]; dv[shift] = R["H0"][q] * (1 - f2) + R["H1"][q] * f2
        on = self.curve[r] & (s > R["L"][r])
        if on.any():
            q = r[on]; u = np.clip((s[on] - R["L"][q]) / np.maximum(R["g"][q], 1e-3), 0, 1)[:, None]; hd = 0.39 * R["chord"][q][:, None]
            a, d = R["P0"][q], R["P1"][q]; b, c = a + R["H0"][q] * hd, d - R["H1"][q] * hd
            xy[on] = (1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * b + 3 * (1 - u) * u ** 2 * c + u ** 3 * d
            dv[on] = 3 * (1 - u) ** 2 * (b - a) + 6 * (1 - u) * u * (c - b) + 3 * u ** 2 * (d - c)
        return xy, np.arctan2(dv[:, 1], dv[:, 0]), r

    def vehicles(self, t):
        t = float(np.clip(t - 1, 0, self.T - 1.001)); k = int(t); f = t - k; e = self.e; i = self.at[k]
        i = i[~e["last"][i]] if f > 0 else i
        h = np.minimum(i + 1, len(e["D"]) - 1)
        D0, D1, m0, m1 = e["D"][i], e["D"][h], e["sp"][i], e["sp"][h]; dD = np.maximum(D1 - D0, 0)
        m0 = np.minimum(m0, 3 * dD); m1 = np.minimum(m1, 3 * dD)                  # keeps the cubic monotone: nobody rolls back
        D = D0 + f * (m0 + f * ((3 * dD - 2 * m0 - m1) + f * (m0 + m1 - 2 * dD)))
        xy, ang, r = self.xy(e["run"][i], D)
        return dict(vid=e["vid"][i], xy=xy, ang=ang, cls=e["cls"][i], vel=e["vel"][i], brake=(e["vel"][h] < e["vel"][i] - 0.3) | (e["vel"][i] < 0.3),
                    lane=self.run["lane"][r], look_lane=e["lane"][i], look_pos=e["pos"][i])


def draw_vehicles(img, city, v, veh, sprites, frame, clean=None):
    z = v.z; elev = city.n.lelev[veh["lane"] // 3]
    half = np.array(CLS_LEN)[veh["cls"]] / 2                      # positions are front bumpers; sprites are centred
    sx, sy = v.p(veh["xy"][:, 0] - np.cos(veh["ang"]) * half, veh["xy"][:, 1] - np.sin(veh["ang"]) * half)
    ok = (sx > -60) & (sx < v.w + 60) & (sy > -60) & (sy < v.h + 60)
    ids = np.where(ok)[0][np.argsort(elev[ok], kind="stable")]
    if z < 1.6:                                                    # far view: short strokes along the road
        d = ImageDraw.Draw(img)
        for i in ids:
            c = veh["cls"][i]; col = ((90, 200, 255), (235, 235, 235), (255, 205, 60), (255, 70, 70))[c]
            u = np.array([math.cos(veh["ang"][i]), -math.sin(veh["ang"][i])]) * max(1.0, CLS_LEN[c] * z * 0.9)
            d.line([sx[i] - u[0], sy[i] - u[1], sx[i] + u[0], sy[i] + u[1]], fill=col, width=3 if c == 3 else 2)
        return
    deck = clean is None
    for i in list(ids) + [-1]:
        if not deck and (i < 0 or elev[i]):                         # ground traffic is done: put the flyover deck back on top
            deck = True; yc = 3.5 * netmod.BLOCK; hw = 3 * netmod.LANE_W + 1.4
            (ax, ay), (bx, by) = v.p(-netmod.RING, yc + hw), v.p((netmod.G - 1) * netmod.BLOCK + netmod.RING, yc - hw)
            box = (max(0, int(ax)), max(0, int(ay)), min(v.w, int(bx)), min(v.h, int(by) + 1))
            if box[0] < box[2] and box[1] < box[3]:
                img.paste(clean.crop(box), box[:2])
        if i < 0:
            break
        c = int(veh["cls"][i]); vid = int(veh["vid"][i])
        sp, sh = sprites.get(c, (vid * 7919) % 97, z, veh["ang"][i], veh["brake"][i], (frame // 5) % 2)
        x0 = int(round(sx[i] - sp.size[0] / 2)); y0 = int(round(sy[i] - sp.size[1] / 2))
        off = int(max(1, 0.45 * z))
        img.paste((0, 0, 0), (x0 + off, y0 + off), sh)
        img.paste(sp, (x0, y0), sp)


def heat_color(x):
    x = float(np.clip(x, 0, 1))
    return (int(60 + 390 * x), 200, 60) if x < 0.5 else (250, int(200 - 300 * (x - 0.5)), 50)


def lane_need(app, ln):
    return (1 if ln == 0 else 0) if app % 2 == 0 else (3 if ln == 0 else 2)


def road_heat(d, city, v, rec, t, width=3.4, alpha=110, vmin=1.0):
    n = city.n; q = t / 5 - 0.5; k0 = int(np.clip(math.floor(q), 0, len(rec.d["halted"]) - 1)); k1 = min(k0 + 1, len(rec.d["halted"]) - 1); f = np.clip(q - k0, 0, 1)
    h = rec.d["halted"][k0] * (1 - f) + rec.d["halted"][k1] * f
    for g in np.nonzero(h >= vmin)[0]:
        l, ln = divmod(int(g), 3); L = min(n.llen[l], h[g] * 6.8)
        p = city.lane_xy(np.array([l, l]), np.array([ln, ln]), np.array([n.llen[l] - L, n.llen[l]]))
        if v.vis(*p[0]) or v.vis(*p[1]):
            d.line([v.p(*p[0]), v.p(*p[1])], fill=heat_color(min(1.0, h[g] * 6.8 / n.llen[l] * 1.3)) + (alpha,), width=max(2, int(width * v.z)))


def signals(d, city, v, rec, t):
    n = city.n; k = rec.sec(t); ph, yel = rec.s["phase"][k], rec.s["yel"][k]
    for l in np.nonzero(n.lsig >= 0)[0]:
        s = n.lsig[l]
        for ln in range(3):
            if not n.lane_active[l, ln]:
                continue
            p = city.lane_xy(np.array([l]), np.array([ln]), np.array([n.llen[l] + 1.6]))[0]
            if not v.vis(*p, m=10):
                continue
            col = ((255, 200, 0) if yel[s] > 0 else (40, 230, 80)) if ph[s] == lane_need(n.ldir_app[l], ln) else (235, 40, 40)
            q = v.p(*p); r = max(2.5, 0.75 * v.z)
            d.ellipse([q[0] - r - 2, q[1] - r - 2, q[0] + r + 2, q[1] + r + 2], fill=(15, 15, 15, 235)); d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=col)


def closed_lane(d, city, v, rec, t):
    inc = rec.d["inc"][rec.dec(t)]
    if inc[0] < 0 or not inc[1] <= t < inc[2]:
        return
    n = city.n; l, ln = divmod(int(inc[0]), 3); u = n.ldir[l]; w = np.array([u[1], -u[0]]) * 1.55
    at = lambda q: city.lane_xy(np.array([l]), np.array([ln]), np.array([q]))[0]
    a, b = at(6.0), at(n.llen[l] - 6)
    d.polygon([tuple(map(float, v.p(*p))) for p in (a + w, b + w, b - w, a - w)], fill=(255, 120, 0, 60))
    for q in np.arange(6, n.llen[l] - 5, 12):
        p = v.p(*at(q)); r = 0.55 * v.z; d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(255, 110, 0), outline=(255, 255, 255), width=max(1, int(0.2 * v.z)))
    for q in (6.0, n.llen[l] - 6):
        for k in range(4):
            p0, p1 = at(q) + w * (k / 2 - 1), at(q) + w * ((k + 1) / 2 - 1)
            d.line([v.p(*p0), v.p(*p1)], fill=(220, 30, 30) if k % 2 else (255, 255, 255), width=max(2, int(0.8 * v.z)))


def busiest(rec, links, lo, hi, span):
    """Start (s) of the busiest window of `span` seconds on the given links."""
    c = rec.d["cnt"].astype(int).reshape(len(rec.d["cnt"]), -1, 3)[:, links].sum((1, 2)); m = int(span // 5)
    w = np.convolve(c, np.ones(m), "valid"); a, b = int(lo // 5), max(int(lo // 5) + 1, min(int((hi - span) // 5), len(w)))
    k = a + int(np.argmax(w[a:b])); return k * 5.0, w[k] / m


def flow_arrows(d, city, v, rec, t):
    if "share" not in rec.d:
        return
    n = city.n; k = rec.dec(t); share = rec.d["share"][k].astype(float)
    infl = rec.d["inflow"][k].astype(float)
    for s in range(n.nsig):
        c = n.xy[s]
        if not v.vis(*c, m=30):
            continue
        for a in range(4):
            l = n.sig_in[s, a]
            if l < 0:
                continue
            u = n.ldir[l]; right = np.array([u[1], -u[0]])
            for m, turn in ((0, 1), (1, 0), (2, -1)):
                f = infl[s, a] * share[s, a, m]
                if f < 1.5:
                    continue
                p0 = c - u * 10 + right * (3 + 2 * m); side = -right * turn
                p2 = c + u * 10 + right * (3 + 2 * m) if turn == 0 else c + side * 10 + u * (2 if turn > 0 else -2)
                pc = (p0 + p2) / 2 if turn == 0 else c + right * (2 + 1.5 * m) * (1 if turn < 0 else 0.3)
                q = np.linspace(0, 1, 9)[:, None]; pts = (1 - q) ** 2 * p0 + 2 * (1 - q) * q * pc + q ** 2 * p2
                sp = [tuple(map(float, v.p(*p))) for p in pts]; wd = max(2, int(min(f, 14) * 0.13 * v.z))
                d.line(sp, fill=(0, 215, 255, 165), width=wd, joint="curve")
                tip, w = np.array(sp[-1]), np.array(sp[-1]) - np.array(sp[-2]); w /= np.linalg.norm(w) + 1e-6; nr = np.array([-w[1], w[0]]); hs = wd * 1.5 + 3
                d.polygon([tuple(tip + w * hs), tuple(tip + nr * hs * 0.7), tuple(tip - nr * hs * 0.7)], fill=(0, 215, 255, 205))


def camera_boxes(d, city, v, rec, t, veh):
    """What the detector reported at the latest look (once a second). A box rides with the vehicle standing in its cell; a
    report with no vehicle there is drawn where it was reported, dashed white."""
    if "det" not in rec.s:
        return
    n = city.n; k = rec.sec(t); det = rec.s["det"][k]; at = {}
    dist = n.llen[veh["look_lane"] // 3] - veh["look_pos"]
    for i in np.nonzero(dist < 57.6)[0]:
        at.setdefault((int(veh["look_lane"][i]), int(dist[i] // 4.8)), i)
    for l in np.nonzero(n.lsig >= 0)[0]:
        if not v.vis(*(n.xy[n.lb[l]] - n.ldir[l] * 35), m=60):
            continue
        u = n.ldir[l]; right = np.array([u[1], -u[0]])
        cam_ = v.p(*(n.xy[n.lb[l]] - u * 13 - right * 1.5)); r = max(4, 0.8 * v.z)
        d.rectangle([cam_[0] - r, cam_[1] - r * 0.7, cam_[0] + r, cam_[1] + r * 0.7], fill=(20, 20, 20), outline=(0, 255, 200))
        for rank in range(int(n.lnl[l])):
            ln = rank if n.lnl[l] == 3 else (0 if rank == 0 else 2)
            for cell in np.nonzero(det[n.lsig[l], n.ldir_app[l], rank])[0]:
                c = int(det[n.lsig[l], n.ldir_app[l], rank, cell]); halt = c >= 8; c %= 8
                if c == 0:
                    continue
                L = CLS_LEN[c - 1] + 0.8; W_ = CLS_W[c - 1] / 2 + 0.5; i = at.get((int(l) * 3 + ln, int(cell)))
                if i is None:
                    f = city.lane_xy(np.array([l]), np.array([ln]), np.array([n.llen[l] - (cell + 0.5) * 4.8]))[0]; a = n.head[l]; col = (255, 255, 255, 150)
                else:
                    f, a = veh["xy"][i], veh["ang"][i]
                    if (f - n.xy[n.lb[l]]) @ u > -netmod.SETBACK + 1.0:      # already past the stop line, out of the camera's view
                        continue
                    col = (255, 60, 220, 255) if c == 4 else ((255, 170, 0, 235) if halt else (0, 255, 200, 235))
                e = np.array([math.cos(a), math.sin(a)]); s = np.array([-e[1], e[0]]) * W_; f = f + e * 0.4
                pts = [tuple(map(float, v.p(*p))) for p in (f + s, f - e * L + s, f - e * L - s, f - s)]
                d.line(pts + pts[:1], fill=col, width=max(2, int((0.35 if c == 4 else 0.22) * v.z)))
                if c == 4 and i is not None:
                    q = pts[0]; d.text((q[0] + 10, q[1] - 34), "camera: ambulance", fill=(255, 120, 235), font=font(22, True), stroke_width=3, stroke_fill=(0, 0, 0))


def corridor(d, city, v, rec, t, label=True):
    look = json.load(open("results/tuned_v2.json"))["horizon:rl"]["horizon"][0]      # s; signals nearer than this are held
    n = city.n; k = rec.sec(t); s = rec.s
    if "trk_ok" in s:
        for i in np.nonzero(s["trk_ok"][k])[0]:
            k1 = min(k + 1, rec.T - 1); f = (t % 1.0); same = s["trk_vid"][k][i] == s["trk_vid"][k1][i] and s["trk_link"][k][i] == s["trk_link"][k1][i] and s["trk_ok"][k1][i]
            rem = s["trk_rem"][k][i] * (1 - f) + s["trk_rem"][k1][i] * f if same else s["trk_rem"][k][i]
            l = int(s["trk_link"][k][i]); p = n.xy[n.la[l]] + n.ldir[l] * (n.setback_a[l] + max(n.llen[l] - rem, 0)) + np.array([n.ldir[l][1], -n.ldir[l][0]]) * 4.5
            q = v.p(*p); r = max(9, 4.2 * v.z); col = (255, 60, 220) if s["trk_hit"][k][i] else (255, 170, 240)
            for a in range(0, 360, 45):
                d.arc([q[0] - r, q[1] - r, q[0] + r, q[1] + r], a, a + (45 if s["trk_hit"][k][i] else 24), fill=col, width=max(2, int(0.5 * v.z)))
    for amb in rec.d["plan"][rec.dec(t)]:
        sig = amb[:, 0].astype(int); ids = [int(x) for x in sig if x >= 0]
        if len(ids) > 1:
            d.line([tuple(map(float, v.p(*n.xy[x]))) for x in ids], fill=(60, 255, 120, 105), width=max(2, int(1.6 * v.z)))
        for x, e in zip(sig, amb[:, 2]):
            if x < 0:
                continue
            q = v.p(*n.xy[x]); r = max(5, 11 * v.z); hold = e < look
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], outline=(60, 255, 120, 240 if hold else 110), width=max(2, int((0.9 if hold else 0.35) * v.z)))
            if label and hold and v.z > 1.6:
                d.text((q[0] + r * 1.1, q[1] - r * 1.75), "held green for the ambulance", fill=(90, 255, 140), font=font(22, True), stroke_width=3, stroke_fill=(0, 0, 0))


def minimap(city, rec, t, view=None, size=470):
    n = city.n; v = View(700, 700, size / 2700.0, size, size)
    img = Image.new("RGB", (size * 2, size * 2), (24, 28, 34)); d = ImageDraw.Draw(img, "RGBA"); w = View(700, 700, 2 * size / 2700.0, 2 * size, 2 * size)
    for l in range(n.NLK):
        off = np.array([n.ldir[l][1], -n.ldir[l][0]]) * 8
        d.line([tuple(map(float, w.p(*(n.xy[n.la[l]] + off)))), tuple(map(float, w.p(*(n.xy[n.lb[l]] + off))))], fill=(88, 94, 106), width=5 if n.lkind[l] in (3, 4) else 3)
    road_heat(d, city, w, rec, t, width=10, alpha=255, vmin=1.5)
    inc = rec.d["inc"][rec.dec(t)]
    if inc[0] >= 0 and inc[1] <= t < inc[2]:
        l = int(inc[0]) // 3; q = w.p(*((n.xy[n.la[l]] + n.xy[n.lb[l]]) / 2)); d.regular_polygon((float(q[0]), float(q[1]), 18.0), 3, fill=(255, 140, 0), outline=(0, 0, 0))
    corridor(d, city, w, rec, t, label=False)
    if view is not None:
        x0, y0 = view.cx - view.w / 2 / view.z, view.cy + view.h / 2 / view.z; x1, y1 = view.cx + view.w / 2 / view.z, view.cy - view.h / 2 / view.z
        a, b = w.p(x0, y0), w.p(x1, y1); d.rectangle([a[0], a[1], b[0], b[1]], outline=(255, 255, 255), width=4)
    return img.resize((size, size), Image.LANCZOS)


def delay_so_far(rec, k):
    st = rec.d["stats"][k]
    return (st[0] + st[7]) / max(st[8] + st[9] + rec.d["backlog"][k], 1)


def clock(t):
    s = int(7 * 3600 + 30 * 60 + t); return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


NAMES = {"fixed_t": "Fixed-time (tuned)", "maxp_t": "Max-pressure (tuned)", "maxp_t+true": "Max-pressure (tuned) + corridor, exact positions",
         "maxp_t+cam": "Max-pressure (tuned) + camera corridor", "mpc": "MPC with learned forecast (not tuned)", "rl_gt": "Learned policy, true counts",
         "rl_gt+true": "Learned, true counts + corridor, exact positions", "rl_det": "Learned policy + cameras", "rl_det+true": "Learned, cameras + corridor, exact positions",
         "rl_det+cam": "Learned, cameras + camera corridor"}
OURS = "rl_det+cam"


def panel(img, city, rec, t, view, results, legend):
    d = ImageDraw.Draw(img, "RGBA"); x0 = MW
    d.rectangle([x0, 0, W, H], fill=(18, 21, 26)); img.paste(minimap(city, rec, t, view, 470), (x0 + 5, 5))
    d.text((x0 + 14, 10), "Whole city: queues", fill=(230, 230, 230), font=font(18, True))
    k = rec.dec(t); st = rec.d["stats"][k]; y = 488
    d.text((x0 + 18, y), clock(t), fill=(255, 255, 255), font=font(34, True)); d.text((x0 + 190, y + 12), "simulated morning peak", fill=(170, 175, 185), font=font(19)); y += 56
    for a, b in (("Vehicles in the city", f"{int(rec.d['cnt'][k].astype(int).sum())}"), ("Trips completed", f"{int(st[2])}"),
                 ("Mean delay so far", f"{delay_so_far(rec, k):.0f} s per vehicle"), ("Ambulances arrived", f"{int(st[4])}")):
        d.text((x0 + 18, y), a, fill=(170, 175, 185), font=font(20)); d.text((x0 + 245, y), b, fill=(245, 245, 245), font=font(20, True)); y += 31
    y += 12
    for c, s in legend:
        d.rounded_rectangle([x0 + 18, y + 5, x0 + 40, y + 19], radius=4, fill=c); d.text((x0 + 52, y), s, fill=(215, 215, 215), font=font(18)); y += 28
    if results:
        y = 846; d.line([x0 + 18, y - 8, W - 18, y - 8], fill=(70, 75, 85), width=1)
        ns = len(results["rl_det"]["per_seed"]["mean_delay_s"])
        d.text((x0 + 18, y), f"Mean of {ns} unseen rush hours", fill=(255, 255, 255), font=font(19, True))
        y += 28; d.text((x0 + 285, y), "delay", fill=(150, 155, 165), font=font(16)); d.text((x0 + 365, y), "ambulance", fill=(150, 155, 165), font=font(16)); y += 24
        for nm, lab in (("fixed_t", "Fixed-time"), ("maxp_t", "Max-pressure"), ("maxp_t+cam", "Max-pressure + corridor"), (OURS, "Learned + corridor")):
            if nm in results:
                me = nm == OURS; r = results[nm]
                d.text((x0 + 18, y), lab, fill=(120, 220, 255) if me else (200, 200, 200), font=font(19, me))
                d.text((x0 + 285, y), f"{r['mean_delay_s']['mean']:.0f} s", fill=(255, 255, 255), font=font(19, True)); d.text((x0 + 365, y), f"{r['amb_delay_s']['mean']:.0f} s", fill=(255, 255, 255), font=font(19, True)); y += 28


def caption(img, text, sub="", width=MW):
    if not text:
        return
    d = ImageDraw.Draw(img, "RGBA"); d.rectangle([0, H - 96, width, H], fill=(10, 12, 16, 185))
    d.text((28, H - 90), text, fill=(255, 255, 255), font=font(32, True)); d.text((28, H - 44), sub, fill=(215, 218, 224), font=font(22))


LEG = [((40, 230, 80), "Signal: green / red / yellow"), ((250, 110, 50), "Queue (green = short, red = long)")]
LEG_CAM = [((0, 255, 200), "Camera detector: moving vehicle"), ((255, 170, 0), "Camera detector: stopped vehicle")]
LEG_FLOW = [((0, 215, 255), "Forecast of turning flow, next 60 s")]
LEG_AMB = [((255, 60, 220), "Ambulance, seen by a camera"), ((255, 170, 240), "Position estimated between cameras"), ((60, 255, 120), "Corridor: signals on its route")]


# ------------------------------------------------------------------ scenes, each written to its own file
STILLS = 0


def picked(n):
    """All frame numbers, or a few evenly spaced ones when only checking stills."""
    return range(n) if not STILLS else np.linspace(0.02 * n, 0.98 * n - 1, STILLS).astype(int)


class Backdrop:
    """Static city drawn once at double resolution, then cropped on whole pixels so nothing shimmers while the view moves."""
    def __init__(self, city, x0, y0, x1, y1, z):
        self.z = z; self.x0, self.y1 = x0 - MW / 2 / z - 5, y1 + H / 2 / z + 5
        w, h = int((x1 - x0 + MW / z + 10) * z), int((y1 - y0 + H / z + 10) * z)
        self.img = Image.new("RGB", (w, h)); T = 1500
        for px in range(0, w, T):
            for py in range(0, h, T):
                tw, th = min(T, w - px), min(T, h - py)
                v = View(self.x0 + (px + tw / 2) / z, self.y1 - (py + th / 2) / z, 2 * z, 2 * tw, 2 * th)
                self.img.paste(draw_static(city, v).resize((tw, th), Image.LANCZOS), (px, py))

    def view(self, cx, cy):
        px = int(round((cx - self.x0) * self.z - MW / 2)); py = int(round((self.y1 - cy) * self.z - H / 2))
        px = min(max(px, 0), self.img.width - MW); py = min(max(py, 0), self.img.height - H)
        return self.img.crop((px, py, px + MW, py + H)), View(self.x0 + (px + MW / 2) / self.z, self.y1 - (py + H / 2) / self.z, self.z)


def zoom(city, rec, results, emit, t0, t1, path, z, text, sub, spf, legend, boxes=True, arrows=False, plan=True, fade=None):
    ts = np.arange(t0, t1, 1.0 / spf); P = np.array([path(t) for t in ts]); bd = Backdrop(city, P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max(), z); sprites = Sprites()
    for i in picked(len(ts)):
        t = ts[i]; im, v = bd.view(*P[i]); clean = im.copy(); d = ImageDraw.Draw(im, "RGBA"); veh = rec.vehicles(t)
        road_heat(d, city, v, rec, t); closed_lane(d, city, v, rec, t)
        if arrows: flow_arrows(d, city, v, rec, t)
        if plan: corridor(d, city, v, rec, t)
        draw_vehicles(im, city, v, veh, sprites, i, clean); d = ImageDraw.Draw(im, "RGBA"); signals(d, city, v, rec, t)
        if boxes: camera_boxes(d, city, v, rec, t, veh)
        img = Image.new("RGB", (W, H)); img.paste(im, (0, 0)); panel(img, city, rec, t, v, results, legend); caption(img, text, sub)
        if fade: fade(img, i / 30.0)
        emit(img)


def pick_ambulance(city, rec):
    """The ambulance whose trip crosses the most signals after the first ten minutes (one that starts on a city street)."""
    n = city.n; best = (0, None, None); m = (rec.s["cls"] == 3) & (rec.s["lane"] < n.NLK * 3)
    for a in np.unique(rec.s["vid"][m]):
        tt, c = np.nonzero(m & (rec.s["vid"] == a)); lk = rec.s["lane"][tt, c] // 3; sg = n.lsig[lk] >= 0
        if tt[0] < 600 or tt[-1] > rec.T - 5 or n.lkind[lk[0]] != netmod.GATE_IN or not sg[0]:
            continue
        k = len(np.unique(lk[sg])); far = (~sg).mean()
        if far < 0.25 and k > best[0]:
            best = (k, a, tt)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="all"); ap.add_argument("--out", default="runs/video"); ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stills", type=int, default=0, help="save only this many evenly spaced frames as PNG")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    global STILLS; STILLS = a.stills
    city = City(); n = city.n
    results = {s: json.load(open(f"results/eval_v2_final{t}.json")) for s, t in ((0.6, "06"), (0.72, "072")) if os.path.exists(f"results/eval_v2_final{t}.json")}
    r06 = results.get(0.6, {}); load = lambda nm, *q: Rec(f"runs/rec_{nm.replace('+', '_')}.npz", city, *q)
    scenes = ["1_title", "2_compare", "3_centre", "4_incident", "5_ambulance", "6_results"]
    for sc in scenes if a.scene == "all" else [a.scene]:
        fn = f"{a.out}/{sc}.mp4"
        if os.path.exists(fn) and not a.stills:
            continue
        frames = []; wr = None if a.stills else imageio.get_writer(fn + ".tmp.mp4", fps=a.fps, codec="libx264", quality=None, macro_block_size=1,
                                                                   ffmpeg_params=["-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p", "-threads", "2"])
        SCENE[sc](city, load, results, (lambda im: frames.append(im.copy())) if a.stills else (lambda im: wr.append_data(np.asarray(im))))
        if a.stills:
            for q, im in enumerate(frames):
                im.save(f"{a.out}/{sc}_{q}.png")
        else:
            wr.close(); os.replace(fn + ".tmp.mp4", fn)
        print("RESULT scene", sc, flush=True)


def s_title(city, load, results, emit):
    rec = load(OURS, 1300, 1330); c = city.n.xy[27]

    def words(img, s):
        d = ImageDraw.Draw(img, "RGBA"); d.rectangle([0, 330, MW, 590], fill=(10, 12, 16, 190))
        d.text((70, 360), "Learning to run a city's traffic lights", fill=(255, 255, 255), font=font(60, True))
        d.text((70, 448), "64 signals, one shared policy trained in simulation. Cameras count the vehicles,", fill=(225, 228, 234), font=font(30))
        d.text((70, 490), "spot ambulances and clear their route.", fill=(225, 228, 234), font=font(30))
        d.text((70, 542), "Simulated city; every road and vehicle is drawn by the project's own code.", fill=(160, 166, 176), font=font(21))
    zoom(city, rec, results.get(0.6, {}), emit, 1300, 1318, lambda t: (c[0] - 40 + (t - 1300) * 4, c[1] + 40), 3.6, "", "", 10, LEG, boxes=False, plan=False, fade=words)


def s_compare(city, load, results, emit):
    names = [("fixed_t", (235, 120, 90)), ("maxp_t", (240, 200, 90)), (OURS, (120, 220, 255))]; recs = [load(nm) for nm, _ in names]; n = city.n
    P = 640; mh = 620; v = View(700, 700, mh / 2560.0, P, mh); bg = draw_static(city, View(700, 700, 2 * mh / 2560.0, 2 * P, 2 * mh)).resize((P, mh), Image.LANCZOS)
    bg = Image.blend(bg, Image.new("RGB", bg.size, (24, 28, 34)), 0.55)
    halted = [np.array([r.d["halted"][k].astype(int).sum() + r.d["backlog"][k] for k in range(len(r.d["halted"]))]) for r in recs]; top = max(h.max() for h in halted) * 1.08
    N = 24 * 30
    for i in picked(N):
        t = 30 + (3560 - 30) * i / N; img = Image.new("RGB", (W, H), (18, 21, 26)); d = ImageDraw.Draw(img, "RGBA")
        for j, ((nm, col), r) in enumerate(zip(names, recs)):
            im = bg.copy(); dd = ImageDraw.Draw(im, "RGBA"); road_heat(dd, city, v, r, t, width=13, alpha=235, vmin=1.5); draw_vehicles(im, city, v, r.vehicles(t), None, i)
            inc = r.d["inc"][r.dec(t)]
            if inc[0] >= 0 and inc[1] <= t < inc[2]:
                l = int(inc[0]) // 3; q = v.p(*((n.xy[n.la[l]] + n.xy[n.lb[l]]) / 2)); ImageDraw.Draw(im).regular_polygon((float(q[0]), float(q[1]), 11.0), 3, fill=(255, 140, 0), outline=(0, 0, 0))
            img.paste(im, (j * P, 96)); k = r.dec(t)
            d.text((j * P + 20, 12), NAMES[nm] if nm != OURS else "Learned + cameras + corridor", fill=col, font=font(30, True))
            d.text((j * P + 20, 54), f"mean delay so far  {delay_so_far(r, k):.0f} s per vehicle", fill=(235, 235, 235), font=font(23))
            if j: d.line([(j * P, 0), (j * P, 96 + mh)], fill=(70, 75, 85), width=2)
        ch = Image.new("RGB", (3120, 500), (18, 21, 26)); c2 = ImageDraw.Draw(ch); x0, x1, y0, y1 = 170, 2940, 80, 420      # drawn at 2x, then reduced
        for g in range(0, int(top), 200):
            y = y1 - (y1 - y0) * g / top; c2.line([x0, y, x1, y], fill=(52, 57, 66), width=2); c2.text((x0 - 14, y), str(g), fill=(150, 155, 165), font=font(36), anchor="rm")
        for m in range(0, 61, 10):
            c2.text((x0 + (x1 - x0) * m / 60, y1 + 14), clock(m * 60)[:5], fill=(150, 155, 165), font=font(36), anchor="ma")
        c2.text((x0, 4), "Vehicles stopped or waiting to enter the city", fill=(235, 235, 235), font=font(44, True))
        k = recs[0].dec(t); ends = []
        for (nm, col), h in zip(names, halted):
            pts = [(x0 + (x1 - x0) * q * 5 / 3600, y1 - (y1 - y0) * h[q] / top) for q in range(k + 1)]
            if len(pts) > 1: c2.line(pts, fill=col, width=7, joint="curve")
            ends.append([pts[-1][1], h[k], col, pts[-1][0]])
        ends.sort(key=lambda e: e[0]); ly = [e[0] for e in ends]
        ly[1] = max(ly[1], ly[0] + 44); ly[2] = max(ly[2], ly[1] + 44); sh = max(0, ly[2] - y1); ly = [q - sh * (a + 1) / 3 for a, q in enumerate(ly)]
        for (y, val, col, x), q in zip(ends, ly):
            c2.text((x + 20, q), str(int(val)), fill=col, font=font(40, True), anchor="lm")
        img.paste(ch.resize((1560, 250), Image.LANCZOS), (0, 728))
        d.text((1600, 742), clock(t)[:5], fill=(255, 255, 255), font=font(64, True))
        d.text((1600, 830), "same arrivals, same lane\nclosure (orange triangle)\nin all three cities", fill=(190, 195, 205), font=font(22), spacing=6)
        caption(img, "One rush hour, three controllers", "Unseen traffic (seed 10000), played about 150 times faster than real time. Baselines were tuned on separate traffic.", W); emit(img)


def s_centre(city, load, results, emit):
    n = city.n; full = np.load(f"runs/rec_{OURS.replace('+', '_')}.npz"); info = type("I", (), dict(d=dict(cnt=full["cnt"])))
    best = max(((busiest(info, [l for l in n.sig_in[s] if l >= 0], 1200, 2400, 75), s) for s in range(n.nsig) if (n.sig_in[s] >= 0).all()), key=lambda q: q[0][1])
    (t0, k), sg = best; c = n.xy[sg]; print("busiest junction", sg, "from", t0, "vehicles", round(k, 1), flush=True); rec = load(OURS, t0, t0 + 80)
    zoom(city, rec, results.get(0.6, {}), emit, t0 + 1, t0 + 75, lambda t: (c[0] - 25 + (t - t0) * 0.7, c[1] - 8), 5.0, "What the cameras see: the busiest junction of the hour",
         "A small network finds each vehicle within 58 m of the stop line; these counts drive the signals. Shown 3x real time.", 10, LEG + LEG_CAM + LEG_FLOW, arrows=True)


def s_incident(city, load, results, emit):
    n = city.n; full = np.load(f"runs/rec_{OURS.replace('+', '_')}.npz"); inc = full["inc"][0]
    if inc[0] < 0:
        return
    l = int(inc[0]) // 3; info = type("I", (), dict(d=dict(cnt=full["cnt"]))); t0, k = busiest(info, [l], float(inc[1]) + 60, min(float(inc[2]), 3590), 35)
    print("closure on link", l, "from", inc[1], "to", inc[2], "shown from", t0, "vehicles", k, flush=True)
    p = (n.xy[n.la[l]] + n.xy[n.lb[l]]) / 2; rec = load(OURS, t0, t0 + 60)
    zoom(city, rec, results.get(0.6, {}), emit, t0 + 1, t0 + 34, lambda t: (p[0], p[1] - 8), 4.6, "A lane is closed on a main road",
         "The middle lane is blocked and the road slows to half speed. The policy met random closures in training. Shown 3x real time.", 10, LEG + LEG_CAM)


def s_ambulance(city, load, results, emit):
    rec = load(OURS); k, vid, ts = pick_ambulance(city, rec); print("ambulance", vid, "signals", k, "from", ts[0], "to", ts[-1], flush=True)
    t0, t1 = ts[0] + 2.0, min(ts[-1], ts[0] + 200); q = np.arange(t0, t1 + 0.05, 0.1); XY = []
    for t in q:
        v = rec.vehicles(t); m = v["vid"] == vid; XY.append(v["xy"][m][0] if m.any() else XY[-1])
    XY = np.array(XY); w = np.hanning(61); w /= w.sum(); pad = np.pad(XY, ((30, 30), (0, 0)), mode="edge"); XY = np.stack([np.convolve(pad[:, i], w, "valid") for i in (0, 1)], 1)
    path = lambda t: XY[min(int(round((t - t0) * 10)), len(XY) - 1)]
    zoom(city, rec, results.get(0.6, {}), emit, t0, t1 - 1, path, 4.6, "Ambulance corridor triggered by the cameras",
         "Dispatch gives the route; the position comes only from cameras. The corridor starts after two sightings. Shown 4x real time.", 7.5, LEG[:1] + LEG_AMB, boxes=True)


def s_results(city, load, results, emit):
    img = Image.new("RGB", (W, H), (18, 21, 26)); d = ImageDraw.Draw(img); ns = len(results[0.6]["rl_det"]["per_seed"]["mean_delay_s"])
    d.text((80, 50), "Results on unseen traffic", fill=(255, 255, 255), font=font(50, True))
    d.text((80, 118), f"{ns} rush hours per demand level, mean \u00b1 standard deviation between hours. Lower is better.", fill=(185, 190, 200), font=font(25))
    X = (900, 1130, 1400, 1630); y = 185
    d.text((X[0], y), "Normal demand", fill=(255, 255, 255), font=font(26, True)); d.text((X[2], y), "Heavy demand (+20 %)", fill=(255, 255, 255), font=font(26, True)); y += 40
    for x, s in zip(X, ("delay, s/vehicle", "ambulance, s") * 2):
        d.text((x, y), s, fill=(160, 165, 175), font=font(22))
    y += 44
    for nm in ("fixed_t", "maxp_t", "maxp_t+cam", "mpc", "rl_det", "rl_det+cam", "rl_det+true"):
        me = nm == OURS
        if me: d.rounded_rectangle([60, y - 9, 1860, y + 47], radius=10, fill=(28, 52, 66))
        d.text((80, y), NAMES[nm], fill=(120, 220, 255) if me else (232, 232, 232), font=font(28, me))
        for q, sc in enumerate((0.6, 0.72)):
            r = results[sc].get(nm)
            if r:
                for x, key in ((X[2 * q], "mean_delay_s"), (X[2 * q + 1], "amb_delay_s")):
                    d.text((x, y), f"{r[key]['mean']:.0f} \u00b1 {np.std(r['per_seed'][key], ddof=1):.0f}", fill=(255, 255, 255), font=font(28, True))
        y += 62
    e = json.load(open("runs/cam_v2/eval_test.json"))["dropin_argmax"]; y += 22
    for s in (f"Camera detector, unseen traffic: finds {100 * e['amb_recall']:.0f} % of ambulances with {100 * e['amb_precision']:.0f} % precision; {100 * e['veh_recall']:.0f} % of all vehicles with {100 * e['veh_precision']:.0f} % precision.",
              "Limits: simulated traffic and camera images only. Whole-road occupancy comes from loop counters, ambulance routes from dispatch.",
              "Heavy demand: max-pressure with the camera corridor gets ambulances through at least as fast as the learned policy, but all other traffic waits longer.",
              "The exact-position row shows what perfect ambulance tracking would give; it could not be used on a real street."):
        d.text((80, y), s, fill=(200, 208, 220), font=font(23)); y += 38
    for _ in picked(9 * 30):
        emit(img)


SCENE = {"1_title": s_title, "2_compare": s_compare, "3_centre": s_centre, "4_incident": s_incident, "5_ambulance": s_ambulance, "6_results": s_results}

if __name__ == "__main__":
    main()
