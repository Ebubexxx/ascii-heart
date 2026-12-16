"""MIDNIGHT GARDEN No. 02 - SPIDER LILY, a red higanbana that bursts open over dark water.

A glowing bud stands in still water. One after the other its seven flowers fold outwards, the
narrow petals curl back on themselves and the long filaments shoot out like fireworks. More
lilies light up along the far shore, golden sparks leave the anthers, then the whole plant
melts into red embers that sink into the water and rise again as a new stem. Seamless 15 s loop.
Somewhere in the water a small golden koi passes by.

Run:  python spider_lily.py   (live preview, 1080x1120, 30 fps)
Keys: ESC quit | SPACE pause | H title on/off | S save PNG
"""
import math
from pathlib import Path

import numpy as np
import pygame

W, H = 1080, 1120
FPS = 30
PERIOD = 15.0
TAU = math.tau

START = 2.7                             # the video opens on this moment of the plant's life
F, HORIZON, EYE = 1150.0, 735.0, .30
DEPTH = 6.0                             # distance of the hero plant
HEAD = 1.84                             # height of the flower head above the water
SHORE = HORIZON + EYE * F / DEPTH       # water line at the stem
MELT = 11.9
FLOWERS = 7
OPEN = np.array([0., .9, .3, 1.2, .6, 1.5, .15]) + 2.9      # opening time of every flower

CHARS = " .:-=+*o%#@|/\\~'"
IDX = {c: i for i, c in enumerate(CHARS)}
SIZES = np.array([6, 7, 8, 9, 10, 11, 12, 14])
TONE = np.array([IDX[c] for c in ".:-=+*o%#@"])
DIR = np.array([IDX[c] for c in "-/|\\"])

NIGHT = np.array([.016, .010, .030])
RED = np.array([(.10, .000, .030), (.50, .008, .060), (.96, .060, .095), (1., .36, .27), (1., .84, .70)])
STEM = np.array([(.04, .03, .03), (.15, .15, .07), (.42, .34, .13), (.86, .58, .25), (1., .85, .55)])
GOLD = np.array([(.10, .035, .01), (.60, .24, .04), (1., .62, .12), (1., .88, .46), (1., .98, .86)])


def smooth(e0, e1, x):
    u = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return u * u * (3 - 2 * u)


def spring(x):
    """0 -> 1 with a small elastic overshoot."""
    x = np.clip(x, 0, None)
    return 1 - np.exp(-5.2 * x) * (np.cos(6.5 * x) + .8 * np.sin(6.5 * x))


def ramp(p, b):
    b = np.clip(b, 0, 1) * (len(p) - 1)
    i = np.minimum(b.astype(int), len(p) - 2)
    return p[i] + (p[i + 1] - p[i]) * (b - i)[..., None]


def unit(v):
    return v / np.sqrt((v * v).sum(-1, keepdims=True) + 1e-12)


def stroke(dx, dy):
    """The character that runs along a screen direction."""
    return DIR[np.digitize(np.degrees(np.arctan2(-dy, dx)) % 180, [22.5, 67.5, 112.5, 157.5]) % 4]


def project(P):
    s = F / P[..., 2]
    return W / 2 + P[..., 0] * s, HORIZON - (P[..., 1] - EYE) * s, P[..., 2]


class GlyphCache:
    """Pre-rendered glyphs keyed by font size, character and 5-bit RGB colour."""
    def __init__(self, name):
        self.fonts = [pygame.font.SysFont(name, int(s), bold=True) for s in SIZES]
        self.cache = {}

    def blit(self, target, x, y, chars, rgb, size):
        x, y, chars, rgb = x.ravel(), y.ravel(), chars.ravel(), rgb.reshape(-1, 3)
        ok = (rgb.max(-1) > .05) & (x > -9) & (x < W + 9) & (y > -9) & (y < H + 9)
        q = (np.clip(rgb[ok], 0, 1) * 31.99).astype(np.int64)
        f = int(np.abs(SIZES - size).argmin())
        keys = (f * 32 + chars[ok]) * 32768 + q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
        seq = []
        for key, px, py in zip(keys.tolist(), np.rint(x[ok]).astype(int).tolist(), np.rint(y[ok]).astype(int).tolist()):
            g = self.cache.get(key)
            if g is None:
                col = tuple(int(c * 8.2) for c in ((key >> 10) & 31, (key >> 5) & 31, key & 31))
                surf = self.fonts[key >> 20].render(CHARS[(key >> 15) & 31], True, col).convert_alpha()
                g = self.cache[key] = (surf, surf.get_width() // 2, surf.get_height() // 2)
            seq.append((g[0], (px - g[1], py - g[2])))
        target.blits(seq, doreturn=False)


# ------------------------------------------------------------------ the plant
class Umbel:
    """Seven flowers around the top of a stem, each with six petals and seven long filaments."""
    def __init__(self, nu, nv, ns, seed):
        rng = np.random.default_rng(seed)
        self.u, self.v, self.s = np.linspace(0, 1, nu), np.linspace(-1, 1, nv), np.linspace(0, 1, ns)
        self.az = np.arange(FLOWERS) * TAU / FLOWERS + rng.uniform(-.10, .10, FLOWERS)
        self.el = np.radians(np.array([6., 36., 12., 44., 2., 30., 20.]))
        self.roll = rng.uniform(0, TAU, FLOWERS)
        self.lt = rng.uniform(.93, 1.07, (FLOWERS, 6))
        self.ls = rng.uniform(.90, 1.10, (FLOWERS, 7))
        self.ph = rng.uniform(0, TAU, (FLOWERS, 7))

    def build(self, center, size, yaw, opening, shoot, grow, t):
        """opening, shoot: one value per flower. Returns petal points, normals, filament points."""
        o = opening[:, None]
        el = math.pi / 2 - (math.pi / 2 - self.el) * (.10 + .90 * smooth(0, .75, opening))      # buds fold outwards
        az = self.az + yaw
        A = np.stack([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)], -1)
        side = np.stack([-np.sin(az), np.zeros(FLOWERS), np.cos(az)], -1)
        top = np.cross(A, side)
        base = center + A * (.10 + .30 * opening)[:, None] * size

        # petals: a strip whose direction turns from the axis right back over itself
        psi = self.roll[:, None] + np.arange(6) * TAU / 6
        R = np.cos(psi)[..., None] * side[:, None] + np.sin(psi)[..., None] * top[:, None]
        B = np.cross(A[:, None], R)
        o6 = o[..., None]
        breathe = .05 * np.sin(1.5 * t + self.ph[:, :6])[..., None]
        ang = np.radians(3 + 29 * o6) + (np.radians(112) * o6 ** 1.4 + breathe * o6) * self.u ** 1.8
        T = np.cos(ang)[..., None] * A[:, None, None] + np.sin(ang)[..., None] * R[:, :, None]
        L = (1.26 * size * self.lt * (.30 + .28 * grow + .42 * smooth(0, .8, o)))[..., None, None]
        P = np.cumsum(T, 2) - T[:, :, :1]
        P = base[:, None, None] + P * L / (len(self.u) - 1)
        N = np.cross(T, B[:, :, None])
        w = .064 * size * np.sin(math.pi * np.clip(.07 + .93 * self.u, 0, 1) ** .72) ** .75 * (.55 + .45 * o6)
        ruffle = .034 * size * o6 * np.sin(26 * self.u + self.ph[:, :6, None] * 2)
        v = self.v[None, None, None, :, None]
        Q = P[:, :, :, None] + B[:, :, None, None] * (w[..., None, None] * v) \
            + N[:, :, :, None] * (ruffle[..., None, None] * v * np.abs(v) - .35 * w[..., None, None] * v * v)

        # filaments: long, thin, sweeping upwards
        psi = self.roll[:, None] + .4 + np.arange(7) * TAU / 7
        R = np.cos(psi)[..., None] * side[:, None] + np.sin(psi)[..., None] * top[:, None]
        sh = shoot[:, None, None]
        ang = np.radians(9) + np.radians(26) * self.s ** .8 + 2.6 * np.clip(1 - sh, 0, 1) * self.s ** 2
        D = np.cos(ang)[..., None] * A[:, None, None] + np.sin(ang)[..., None] * R[:, :, None]
        sway = .10 * np.sin(1.9 * t + self.ph)[..., None] * self.s ** 2
        D = D + np.stack([sway, 1.0 * self.s ** 1.8 * np.ones_like(sway), 0 * sway], -1)
        D = unit(D)
        S = np.cumsum(D, 2) - D[:, :, :1]
        S = base[:, None, None] + S * (1.40 * size * self.ls * np.clip(shoot, 0, 1.2)[:, None])[..., None, None] / (len(self.s) - 1)
        return Q, N, S


class Scene:
    def __init__(self):
        pygame.font.init()
        mono = 'consolas,dejavusansmono,couriernew,monospace'
        self.glyphs = GlyphCache(mono)
        self.title_font = pygame.font.SysFont(mono, 22, bold=True)
        self.small_font = pygame.font.SysFont(mono, 16, bold=True)
        self.show_title = True
        self.surface = pygame.Surface((W, H))
        self.low = pygame.Surface((W // 4, H // 4))
        rng = np.random.default_rng(5)
        self.hero = Umbel(40, 9, 76, 3)
        self.rank_p = rng.random((FLOWERS, 6, 40, 9))
        self.rank_s = rng.random((FLOWERS, 7, 76))
        self.rank_t = rng.random((150, 5))
        self.grain = rng.random((FLOWERS, 6, 40, 9))
        # the far shore
        self.far = []
        zs = np.linspace(26, 11, 18)
        for i, z in enumerate(zs):
            lane = (i * 7 % 18 + rng.uniform(.25, .75)) / 18 - .5          # spread evenly across the picture
            x = (lane + math.copysign(.05, lane)) * z * .92
            self.far.append(dict(x=x, z=z, u=Umbel(15, 3, 20, 50 + i), h=rng.uniform(1.0, 1.9), s=rng.uniform(.62, .86),
                                 t=5.2 + 2.6 * abs(x) / (.5 * z) + rng.uniform(0, 1.2), yaw=rng.uniform(0, TAU)))
        n = 190
        self.stars = (rng.uniform(0, W, n), rng.uniform(0, HORIZON - 40, n), rng.integers(1, 5, n), rng.uniform(0, TAU, n))
        n = 34
        self.flies = dict(x=rng.uniform(-3.2, 3.2, n), y=rng.uniform(.15, 2.6, n), z=rng.uniform(4.5, 11, n),
                          m=rng.integers(1, 4, (n, 3)), ph=rng.uniform(0, TAU, (n, 3)))
        n = FLOWERS * 7 * 26
        v = rng.normal(0, 1, (n, 3))
        self.spark = dict(v=unit(v) * rng.uniform(.25, 1.0, (n, 1)), d=rng.uniform(0, .9, n), life=rng.uniform(1.1, 2.3, n), k=rng.random(n))
        gx, gy = np.meshgrid((np.arange(W // 8) + .5) * 8, SHORE - 44 + (np.arange(int((H - SHORE + 44) // 10)) + .5) * 10)
        self.wx, self.wy = gx, gy
        yy, xx = np.mgrid[0:H // 8, 0:W // 8]
        self.sx, self.sy = (xx + .5) * 8, (yy + .5) * 8

    # ------------------------------------------------------------ timeline
    def _life(self, tau):
        self.stem = float(smooth(0, 2.5, tau))
        self.bud = float(smooth(1.5, 2.9, tau))
        self.open = np.asarray(smooth(0, 2.3, tau - OPEN))
        self.shoot = np.where(tau > OPEN + .75, spring((tau - OPEN - .75) / 1.25), 0.)
        self.yaw = .4 + .15 * tau
        self.full = float(smooth(3.0, 6.5, tau) * (1 - smooth(MELT, MELT + 2.2, tau)))
        sway = .05 * math.sin(1.1 * tau) * self.stem
        self.head = np.array([sway, HEAD * self.stem, DEPTH])
        self.bend = .16 * math.sin(.5 * tau + .4)

    def _stem_curve(self, s):
        x = self.head[0] * s ** 2 + self.bend * np.sin(math.pi * s) * self.stem
        return np.stack([x, self.head[1] * s, np.full_like(s, DEPTH)], -1)

    def _melt(self, P, rank, tau):
        """Characters let go, swirl down around the stem and sink into the water."""
        if tau <= MELT:
            return P, np.zeros_like(rank)
        p = np.clip((tau - MELT - 1.05 * rank) / 1.75, 0, 1)
        r = np.hypot(P[..., 0], P[..., 2] - DEPTH)
        a = np.arctan2(P[..., 2] - DEPTH, P[..., 0]) + 1.9 * p ** 1.5
        r = r * (1 - .80 * p ** 1.6) + .22 * np.sin(math.pi * p) * (rank - .3)
        y = P[..., 1] * (1 - p ** 2.1) + .28 * np.sin(math.pi * np.minimum(1.6 * p, 1)) * rank
        Q = np.stack([r * np.cos(a), y, DEPTH + r * np.sin(a)], -1)
        return np.where((p > 0)[..., None], Q, P), p

    # ------------------------------------------------------------ backdrop
    def _sky(self, tau, ph):
        x, y = self.sx, self.sy
        hx, hy, _ = project(self.head)
        self.hx, self.hy = float(hx), float(hy)
        base = NIGHT * (1.0 - .45 * np.clip((HORIZON - y) / HORIZON, 0, 1))[..., None]
        late = tau if tau > 4 else tau + PERIOD                  # the far shore stays lit while the hero is reborn
        shore = float(smooth(5, 8.5, late) * (1 - smooth(15, 18.4, late)))
        mist = np.exp(-((y - HORIZON + 22) / 62) ** 2)
        base = base + mist[..., None] * (np.array([.045, .014, .050]) + np.array([.135, .010, .030]) * shore)
        d2 = (x - self.hx) ** 2 + ((y - self.hy) * 1.05) ** 2
        base = base + np.exp(-d2 / 330. ** 2)[..., None] * np.array([.145, .006, .030]) * self.full
        base = base + np.exp(-d2 / 70. ** 2)[..., None] * np.array([.20, .045, .03]) * self.bud * (1 - .7 * self.full) * (1 - float(smooth(MELT, MELT + 1.5, tau)))
        base = np.where((y > HORIZON)[..., None], base * .62 + NIGHT * .2, base)
        img = pygame.surfarray.make_surface((np.clip(base, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
        pygame.transform.smoothscale(img, (W, H), self.surface)
        sx, sy, m, p = self.stars
        b = .18 + .42 * (.5 + .5 * np.sin(2 * m * ph + p))
        self.glyphs.blit(self.surface, sx, sy, np.where(b > .5, IDX['+'], IDX['.']), np.array([.90, .78, .92]) * b[:, None], 8)

    def _far_shore(self, tau):
        tau = tau if tau > 4 else tau + PERIOD
        for f in self.far:
            on = float(smooth(0, 1.5, tau - f['t'])) * (1 - float(smooth(0, 1.5, tau - 14.6 - .6 * (f['t'] - 5.2))))
            if on <= .02:
                continue
            o = np.full(FLOWERS, .25 + .75 * float(smooth(0, 1.7, tau - f['t'])))
            sh = np.full(FLOWERS, float(spring((tau - f['t'] - .5) / 1.2)) if tau > f['t'] + .5 else 0.)
            c = np.array([f['x'] + .04 * math.sin(1.2 * tau + f['z']), f['h'], f['z']])
            Q, N, S = f['u'].build(c, .82 * f['s'], f['yaw'] + .1 * tau, o, sh, 1., tau)
            haze = math.exp(-(f['z'] - 8) / 15)
            flash = 1 + .8 * math.exp(-((tau - f['t'] - .9) / .35) ** 2)
            k = (.45 + .55 * on) * haze * .80 * flash
            lit = lambda a: (np.random.default_rng(7).random(a.shape) < on)[..., None] * k      # lights up character by character
            s = np.linspace(0, 1, int(f['h'] * F / f['z'] / 6))
            x, y, _ = project(np.stack([np.full_like(s, c[0]), f['h'] * s, np.full_like(s, f['z'])], -1))
            self.glyphs.blit(self.surface, x, y, np.full(len(s), IDX['|']), ramp(STEM, .30 + .25 * s) * lit(x), 7)
            x, y, _ = project(S)
            b = .42 + .30 * f['u'].s
            self.glyphs.blit(self.surface, x, y, stroke(np.gradient(x, axis=2), np.gradient(y, axis=2)),
                             np.broadcast_to(ramp(RED, b), x.shape + (3,)) * lit(x) * .85, 6)
            self.glyphs.blit(self.surface, x[..., -1], y[..., -1], np.full((FLOWERS, 7), IDX['*']), GOLD[3] * lit(x[..., -1]), 7)
            x, y, _ = project(Q)
            b = .40 + .25 * np.abs(N[..., 1]) + .12 * f['u'].u
            self.glyphs.blit(self.surface, x, y, np.broadcast_to(stroke(np.gradient(x, axis=2), np.gradient(y, axis=2)), x.shape),
                             np.broadcast_to(ramp(RED, b)[..., None, :], x.shape + (3,)) * lit(x), 7)

    # ------------------------------------------------------------ the hero
    def _draw_stem(self, tau):
        if self.stem <= .01:
            return
        n = 150
        s = np.linspace(0, 1, n)
        C = self._stem_curve(s)
        v = np.linspace(-1, 1, 5)
        wide = .050 - .014 * s + .020 * self.bud * np.exp(-((s - 1) / .035) ** 2)
        P = np.repeat(C[:, None], 5, 1)
        P[..., 0] += wide[:, None] * v
        gone = float(smooth(MELT + .5, MELT + 1.5, tau))
        if gone < 1:
            x, y, _ = project(C)
            w = wide * F / DEPTH
            poly = np.concatenate([np.stack([x - w, y], -1), np.stack([x + w, y], -1)[::-1]])
            c = np.array([.085, .060, .040]) * (1 - gone) + NIGHT * gone
            pygame.draw.polygon(self.surface, tuple(int(q * 255) for q in c), poly.tolist())
        P, p = self._melt(P, self.rank_t, tau)
        x, y, _ = project(P)
        tip = np.exp(-(1 - s) * self.head[1] / .30)[:, None] * (1 - .55 * self.full)              # the growing tip glows
        rise = .30 * np.exp(-(((s * 1.5 - tau * .8) % 1.5 - .75) / .10) ** 2)[:, None]            # light climbing the stem
        b = .24 + .26 * (1 - v ** 2) + .16 * (v < -.2) + .50 * tip + rise * (1 - v ** 2)
        col = ramp(STEM, b) + np.array([.55, .02, .05]) * (.45 * self.full * np.exp(-(1 - s) * 3.2))[:, None, None]
        loose = p > .04
        col = np.where(loose[..., None], ramp(RED, .75 - .3 * p), col) * (1 - smooth(.86, 1, p))[..., None]
        ch = np.where(loose, IDX['*'], np.where(np.abs(v) > .9, IDX['|'], IDX[':']))
        self.glyphs.blit(self.surface, x, y, ch, col, 9)

    def _draw_head(self, tau):
        if self.bud <= .02:
            return
        h = self.hero
        Q, N, S = h.build(self.head, 1.0 * (.25 + .75 * self.bud), self.yaw, self.open, self.shoot, self.bud, tau)
        x0, y0, z0 = project(Q)
        solid = 1 - float(smooth(MELT, MELT + .55, tau))
        Qm, p = self._melt(Q, self.rank_p, tau)
        x, y, z = project(Qm)

        # light: from above, through the thin petals, with bright veins and margins
        light = unit(np.array([-.35, .85, -.45]))
        diff = np.abs(N @ light)
        front = np.abs(N[..., 2])
        v, u = h.v, h.u
        wave = .26 * np.exp(-(((u - tau * .55) % 1 - .5) / .11) ** 2)                # a pulse running out to the tips
        young = (1 - self.open)[:, None, None]
        b = .23 + .27 * diff + .13 * front ** 3 + .12 * u + wave * self.open[:, None, None] + .18 * young
        b = b[..., None] + .15 * np.exp(-(v / .16) ** 2) + .19 * np.abs(v) ** 4 + .09 * (self.grain - .5)
        shade = np.clip(.70 + .36 * (DEPTH + .1 - z0), .34, 1.12)                    # the far side falls into the dark
        b = b * shade
        col = ramp(RED, b)
        dx, dy = np.gradient(x0, axis=2), np.gradient(y0, axis=2)
        edge = (np.abs(v) > .8) | (np.abs(v) < .1)
        ch = np.where(edge, stroke(dx, dy), TONE[np.clip(b * 10, 1, 9).astype(int)])
        loose = p > .03
        fly = np.where(self.rank_p > .72, IDX['*'], np.where(self.rank_p > .35, IDX['+'], IDX['.']))
        ch = np.where(loose, fly, ch)
        ember = ramp(RED, .70 - .25 * p + .22 * (self.rank_p > .9)) * ((1 - smooth(.80, 1, p)) * np.where(self.grain > .55 * smooth(0, .5, p), 1, .0))[..., None]
        col = np.where(loose[..., None], ember, col)

        jobs = []
        step = 3
        nu = len(u)
        for k in range(FLOWERS):
            for j in range(6):
                for a in range(0, nu - 1, step):
                    e = min(a + step, nu - 1)
                    jobs.append((float(z0[k, j, a:e + 1].mean()), 0, k, j, a, e))
        # filaments
        Sm, q = self._melt(S, self.rank_s, tau)
        fx, fy, fz = project(Sm)
        gx, gy, gz = project(S)
        sb = (.50 + .30 * h.s + .30 * np.exp(-(((h.s - tau * .7) % 1 - .5) / .07) ** 2)) * np.clip(.70 + .16 * (DEPTH + .6 - gz), .5, 1.05)
        sc = ramp(RED, sb)
        sc = np.where((q > .03)[..., None], ramp(RED, .9 - .4 * q) * (1 - smooth(.88, 1, q))[..., None], sc)
        sch = np.where(q > .03, IDX['.'], stroke(np.gradient(gx, axis=2), np.gradient(gy, axis=2)))
        for k in range(FLOWERS):
            if self.shoot[k] > .02:
                for j in range(7):
                    for a in range(0, len(h.s), 19):
                        jobs.append((float(gz[k, j, a:a + 19].mean()), 1, k, j, a, a + 19))
        jobs.sort(key=lambda r: -r[0])
        for _, kind, k, j, a, e in jobs:
            if kind:
                self.glyphs.blit(self.surface, fx[k, j, a:e], fy[k, j, a:e], sch[k, j, a:e], sc[k, j, a:e], 9)
                continue
            if solid > .03:
                px = np.concatenate([x0[k, j, a:e + 1, 0], x0[k, j, a:e + 1, -1][::-1]])
                py = np.concatenate([y0[k, j, a:e + 1, 0], y0[k, j, a:e + 1, -1][::-1]])
                c = ramp(RED, np.array(b[k, j, a:e + 1].mean() * .72)) * .62
                c = c * solid + NIGHT * 2 * (1 - solid)
                pygame.draw.polygon(self.surface, tuple(int(m * 255) for m in np.clip(c, 0, 1)), np.stack([px, py], -1).tolist())
            e2 = e if e < nu - 1 else nu
            self.glyphs.blit(self.surface, x[k, j, a:e2], y[k, j, a:e2], ch[k, j, a:e2], col[k, j, a:e2], 9)

        # golden anthers
        on = np.clip(self.shoot, 0, 1)[:, None] * (1 - smooth(MELT, MELT + .7, tau))
        if on.max() > .05:
            self.tips = S[:, :, -1]
            tx, ty, tz = gx[..., -1], gy[..., -1], gz[..., -1]
            near = np.clip(.75 + .2 * (DEPTH + .5 - tz), .5, 1.1)
            pulse = .84 + .16 * np.sin(3 * tau + h.ph)
            for off, c, size in ((-4, IDX['='], 10), (4, IDX['='], 10), (0, IDX['@'], 11)):
                self.glyphs.blit(self.surface, tx + off, ty, np.full(tx.shape, c), ramp(GOLD, (.78 if off else .95) * near * pulse) * on[..., None], size)

    def _sparks(self, tau):
        """Two volleys of pollen sparks leave the anthers."""
        d = self.spark
        for t0 in (7.1, 9.5):
            age = tau - t0 - d['d']
            i = np.flatnonzero((age > 0) & (age < d['life']))
            if not len(i):
                continue
            a = age[i]
            src = self.tips.reshape(-1, 3)[i % (FLOWERS * 7)]
            out = unit(src - self.head)
            travel = (1 - np.exp(-2.2 * a))[:, None]
            P = src + (out * .55 + d['v'][i] * .62) * travel
            P[:, 1] -= .20 * a ** 2
            x, y, _ = project(P)
            f = 1 - a / d['life'][i]
            tw = .65 + .35 * np.sin(22 * a + 40 * d['k'][i])
            b = f ** .7 * tw * (1 - float(smooth(MELT, MELT + .6, tau)))
            self.glyphs.blit(self.surface, x, y, np.where(b > .62, IDX['*'], np.where(b > .32, IDX['+'], IDX['.'])),
                             ramp(GOLD, .42 + .55 * b) * np.clip(1.5 * b, 0, 1)[:, None], 9)

    def _fireflies(self, ph):
        f = self.flies
        a = f['m'] * ph + f['ph']
        x, y, z = project(np.stack([f['x'] + .35 * np.sin(a[:, 0]), f['y'] + .22 * np.sin(a[:, 1]), f['z'] + 0 * a[:, 2]], -1))
        b = (.5 + .5 * np.sin(2 * a[:, 2])) ** 2
        self.glyphs.blit(self.surface, x, y, np.where(b > .6, IDX['o'], IDX['.']), ramp(GOLD, .45 + .5 * b) * (b * np.clip(8 / z, .4, 1))[:, None], 9)

    # ------------------------------------------------------------ water
    def _water(self, tau, ph):
        src = pygame.surfarray.array3d(pygame.transform.smoothscale(self.surface.subsurface((0, 0, W, int(SHORE))), (W // 4, int(SHORE) // 4))).astype(np.float32) / 255
        x, y = self.wx, self.wy
        near = np.clip((y - HORIZON) / (H - HORIZON), .02, 1)
        z = EYE * F / np.maximum(y - HORIZON, 4)
        # ripples: gentle wind waves plus rings around the stem
        swell = np.sin(46 / np.sqrt(z) + 5 * ph + 2.2 * np.sin(x * .011 + 2 * ph)) * .6 + np.sin(71 / np.sqrt(z) - 4 * ph + x * .017) * .4
        dx, dy = x - W / 2, (y - SHORE) * 3.4
        d = np.hypot(dx, dy)
        stir = float(smooth(0, .5, tau) * (1 - smooth(2.2, 4.2, tau)) + smooth(MELT + 1.0, MELT + 1.9, tau) * (1 - smooth(14.2, 15, tau)))
        rings = np.sin(d * .085 - 9 * tau) * np.exp(-d / 270) * (.25 * self.stem * float(1 - smooth(MELT, 14.5, tau)) + stir)
        wave = swell + 2.2 * rings
        mx = x + wave * (3 + 15 * near)
        my = SHORE - (y - SHORE) / .60 + wave * 5
        ix, iy = np.clip((mx / 4).astype(int), 0, src.shape[0] - 1), np.clip((my / 4).astype(int), 0, src.shape[1] - 1)
        refl = src[ix, iy]
        # average a few rows so that thin filaments still leave a trace
        for o in (-2, 2, 4):
            refl = np.maximum(refl, .80 * src[ix, np.clip(iy + o, 0, src.shape[1] - 1)])
        refl = refl * np.clip(1.02 - .38 * near + .22 * wave, .15, 1.15)[..., None]
        sink = float(smooth(MELT + 1.0, MELT + 2.2, tau) * (1 - smooth(14.0, 15, tau)))
        glow = np.exp(-(d / 190) ** 2) * sink + .25 * np.exp(-(d / 120) ** 2) * float(smooth(.1, .8, tau) * (1 - smooth(1.6, 3, tau)))
        refl = refl + glow[..., None] * np.array([.75, .05, .09]) * (.6 + .4 * wave)[..., None]
        crest = np.clip(wave - .62, 0, 1) * (.10 + .12 * near)
        col = refl + crest[..., None] * np.array([.55, .36, .56])
        # soft layer, then characters
        small = pygame.surfarray.make_surface((np.clip(col * (.42 + .5 * np.exp(-np.clip(y - SHORE, 0, None) / 45))[..., None] + NIGHT * .5, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
        y0 = int(SHORE - 44)
        layer = pygame.transform.smoothscale(small, (W, H - y0))
        clip = pygame.Rect(0, int(SHORE) - 12, W, H)
        band = layer.subsurface((0, clip.y - y0, W, H - clip.y))
        self.surface.blit(band, (0, clip.y))
        lum = col.max(-1)
        ch = np.select([lum > .72, lum > .48, lum > .28, lum > .13], [IDX['#'], IDX['='], IDX['~'], IDX['-']], IDX['.'])
        ok = (y > SHORE - 8) & (lum > .055)
        self.glyphs.blit(self.surface, x[ok], y[ok], ch[ok], np.clip(col[ok] * 1.12, 0, 1), 9)

    def _koi(self, t):
        """The hidden golden koi glides through the reflection for a few seconds."""
        show = float(smooth(5.3, 6.2, t) * (1 - smooth(8.0, 8.9, t)))
        if show <= .02:
            return
        q = (t - 5.3) / 3.6
        s, v = np.meshgrid(np.linspace(0, 1, 30), np.linspace(-1, 1, 9), indexing='ij')
        wide = np.interp(s, [0, .08, .25, .55, .74, .80, 1], [.30, .74, 1., .72, .20, .30, 1.30]) * 23
        back = 118 * s
        wig = (2 + 12 * s ** 1.6) * np.sin(7.5 * t - 4.2 * s)
        path = lambda b: (1010 - 400 * q + b, 1010 - 46 * math.sin(2.2 * q + .3))
        px, py = path(back)
        x, y = px, py + (wide * v + wig) * .66 + .10 * back
        fork = (s > .84) & (np.abs(v) < (s - .84) * 4)
        b = (.92 - .40 * np.abs(v) ** 2 - .25 * smooth(.75, 1, s)) * (.85 + .15 * np.sin(y * .8 + 5 * t))
        ch = np.where(s > .78, IDX['-'], TONE[np.clip(b * 9, 2, 9).astype(int)])
        col = ramp(GOLD, b * .88) * (show * .74)
        ok = ~fork
        self.glyphs.blit(self.surface, x[ok], y[ok], ch[ok], col[ok], 8)
        for side in (-1, 1):                                     # pectoral fins
            f = np.linspace(0, 1, 6)
            for k in (0., .4, .8):
                fx, fy = path(118 * .26 + f * (16 + 16 * k))
                self.glyphs.blit(self.surface, fx, fy + side * (15 + f * (24 - 9 * k)) * .66 + 3, np.full(6, IDX['\\' if side > 0 else '/']),
                                 ramp(GOLD, .62 - .25 * f) * show * .8, 7)

    # ------------------------------------------------------------ frame
    def render(self, t):
        t = t % PERIOD
        tau, ph = (t + START) % PERIOD, TAU * t / PERIOD
        self._life(tau)
        self._sky(tau, ph)
        self._far_shore(tau)
        self._fireflies(ph)
        self._draw_stem(tau)
        self._draw_head(tau)
        self._sparks(tau)
        self._water(tau, ph)
        self._koi(t)
        return self._finish()

    def _finish(self):
        pygame.transform.smoothscale(self.surface, self.low.get_size(), self.low)
        a = pygame.surfarray.array3d(self.low).astype(np.float32)
        a *= np.clip((a.max(-1, keepdims=True) - 85) / 150, 0, 1) * .50
        glow = pygame.surfarray.make_surface(a.astype(np.uint8))
        glow = pygame.transform.smoothscale(pygame.transform.smoothscale(glow, (W // 18, H // 18)), (W, H))
        self.surface.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)
        if self.show_title:
            for font, text, y, right, alpha in ((self.title_font, "MIDNIGHT GARDEN", 36, False, 205), (self.small_font, "No. 02  SPIDER LILY", 66, False, 150),
                                                (self.title_font, "pythonwsumy", 36, True, 205)):
                label = font.render(text, True, (255, 205, 196))
                label.set_alpha(alpha)
                self.surface.blit(label, (W - 44 - label.get_width() if right else 44, y))
        return self.surface


def main():
    pygame.init()
    info = pygame.display.Info()
    scale = min(1.0, (info.current_h - 90) / H)
    view = (int(W * scale), int(H * scale))
    screen = pygame.display.set_mode(view)
    pygame.display.set_caption("SPIDER LILY  |  ASCII")
    scene, clock = Scene(), pygame.time.Clock()
    t, paused = 0.0, False
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_h:
                    scene.show_title = not scene.show_title
                elif e.key == pygame.K_s:
                    out = Path(__file__).resolve().parents[1] / 'outputs'
                    out.mkdir(exist_ok=True)
                    pygame.image.save(scene.surface, str(out / f"spider_lily_{t:05.2f}.png"))
        dt = clock.tick(FPS) / 1000
        if not paused:
            t = (t + dt) % PERIOD
        frame = scene.render(t)
        screen.blit(pygame.transform.smoothscale(frame, view) if scale < 1 else frame, (0, 0))
        pygame.display.flip()


if __name__ == '__main__':
    main()
