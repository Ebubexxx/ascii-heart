"""MIDNIGHT GARDEN No. 16 - ROSE BOUQUET, a bouquet of roses in 3D, made of characters.

A bouquet of rosebuds stands wrapped in pleated cream paper with a burgundy satin bow. One by
one the roses open, red and blush pink, their outer petals rolling back at the tips, while the
bouquet turns slowly so you can look around it. Petals drift down through the light, and at the
end the roses close into buds again. Seamless 15 s loop. A golden koi charm hangs from the bow.

Run:  python rose_bouquet.py   (live preview, 1080x1120, 30 fps)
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

START = 0.0                              # the video opens on the rosebuds
F, D = 1150.0, 3.0                       # camera focal length, distance of the bouquet
CX, CY = 540.0, 560.0
LIFT = .58                               # the part of the bouquet that sits in the middle of the picture
PITCH = -.34                             # the top leans towards us so we see into the roses
SWAY = .36                               # how far the bouquet turns left and right

CHARS = " .:-=+*o%#@|/\\~'"
IDX = {c: i for i, c in enumerate(CHARS)}
SIZES = np.array([6, 7, 8, 9, 10, 11, 12, 14])
TONE = np.array([IDX[c] for c in ".:-=+*o%#@"])

RED = np.array([(.07, .00, .02), (.36, .02, .06), (.70, .05, .12), (.95, .28, .30), (1., .74, .70)])
PINK = np.array([(.09, .03, .05), (.46, .15, .23), (.85, .42, .52), (1., .72, .78), (1., .95, .95)])
PAPER = np.array([(.05, .04, .035), (.25, .21, .17), (.58, .51, .42), (.86, .80, .68), (1., .97, .90)])
SATIN = np.array([(.05, .00, .02), (.28, .02, .08), (.58, .06, .16), (.88, .32, .42), (1., .76, .78)])
GREEN = np.array([(.01, .03, .015), (.05, .18, .07), (.16, .40, .15), (.42, .66, .32), (.82, .94, .70)])
WHITE = np.array([(.08, .08, .08), (.40, .40, .38), (.78, .78, .74), (.96, .96, .93), (1., 1., 1.)])
GOLD = np.array([(.12, .05, .02), (.62, .27, .05), (1., .64, .16), (1., .89, .50), (1., .98, .88)])
LIGHT = np.array([-.45, .70, -.55]) / np.linalg.norm([-.45, .70, -.55])


def smooth(e0, e1, x):
    u = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return u * u * (3 - 2 * u)


def ramp(p, b):
    b = np.clip(b, 0, 1) * (len(p) - 1)
    i = np.minimum(b.astype(int), len(p) - 2)
    return p[i] + (p[i + 1] - p[i]) * (b - i)[..., None]


def unit(v):
    return v / np.sqrt((v * v).sum(-1, keepdims=True) + 1e-12)


def project(P):
    z = np.maximum(P[..., 2], .3)
    return CX + F * P[..., 0] / z, CY - F * P[..., 1] / z, z


class GlyphCache:
    """Pre-rendered glyphs keyed by font size, character and 5-bit RGB colour."""
    def __init__(self, name):
        self.fonts = [pygame.font.SysFont(name, int(s), bold=True) for s in SIZES]
        self.cache = {}

    def blit(self, target, x, y, chars, rgb, size):
        x, y, chars, rgb = np.ravel(x), np.ravel(y), np.ravel(chars), np.reshape(rgb, (-1, 3))
        ok = (x > -9) & (x < W + 9) & (y > -9) & (y < H + 9) & (rgb.max(-1) > .04)
        q = (np.clip(rgb[ok], 0, 1) * 31.99).astype(np.int64)
        f = np.digitize(np.broadcast_to(np.ravel(size), chars.shape)[ok], (SIZES[1:] + SIZES[:-1]) / 2)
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


def frame_of(a):
    """Two unit vectors at right angles to the axis a."""
    ref = np.array([1., 0, 0]) if abs(a[1]) > .9 else np.array([0., 1, 0])
    e1 = unit(np.cross(ref, a))
    return e1, np.cross(a, e1)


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
        rng = np.random.default_rng(16)
        # roses: centre, size, colour (0 red, 1 pink); the front is -z
        roses = [((0, 1.30, .0), .29, 0)]
        for j in range(5):                                                   # the upper ring
            ang = math.radians(18 + 72 * j)
            roses.append(((.35 * math.cos(ang), 1.17, .35 * math.sin(ang)), .275, 0))
        for j in range(5):                                                   # the lower ring fills the paper
            ang = math.radians(54 + 72 * j)
            front = abs(math.sin(ang) + 1) < .2
            rr = .44 if front else .52
            roses.append(((rr * math.cos(ang), 1.04 if front else 1.00, rr * math.sin(ang)), .25 if front else .265, 0))
        self.tint = rng.uniform(.80, 1.12, len(roses))
        rows = []
        n_pet = 15
        for k, (c, S, pal) in enumerate(roses):
            c = np.array(c, float)
            a = unit(c - np.array([0, .50, 0]))
            e1, e2 = frame_of(a)
            spin = rng.uniform(0, TAU)
            for i in range(n_pet):
                r = i / (n_pet - 1)
                rows.append(np.concatenate([c, a, e1, e2, [spin + i * math.radians(137.5), 1.05 + .50 * r, S * (.28 + .72 * r) * rng.uniform(.96, 1.04),
                                                         .48 + .86 * r ** 1.3 + rng.normal(0, .03), .34 + .30 * r, r, rng.uniform(0, TAU), k, pal]]))
        p = np.array(rows)
        self.pet = dict(c=p[:, 0:3], a=p[:, 3:6], e1=p[:, 6:9], e2=p[:, 9:12], phi=p[:, 12], alpha=p[:, 13], R=p[:, 14], tho=p[:, 15],
                        thc=p[:, 16], r=p[:, 17], seed=p[:, 18], k=p[:, 19].astype(int), pal=p[:, 20].astype(int))
        # stems: from the foot of every rose down to a cut end below the paper
        self.stems = []
        for k, (c, S, pal) in enumerate(roses):
            c = np.array(c, float)
            a = unit(c - np.array([0, .50, 0]))
            base = c - a * S * .45
            ang = math.atan2(c[2], c[0]) + rng.normal(0, .2)
            end = np.array([.075 * math.cos(ang), -.66 - rng.uniform(0, .07), .075 * math.sin(ang)])
            self.stems.append((base, end, rng.uniform(.68, .95, 2)))
        # leaves reaching out between the roses and the paper
        self.leaves = []
        for a0 in np.linspace(0, TAU, 9, endpoint=False) + .3:
            if abs(((a0 + math.pi / 2) % TAU) - math.pi) < .5:
                continue
            base = np.array([.56 * math.cos(a0), .90, .56 * math.sin(a0)])
            d = unit(np.array([math.cos(a0), .55 + rng.uniform(-.1, .2), math.sin(a0)]))
            self.leaves.append((base, d, rng.uniform(.36, .48), rng.uniform(.12, .15), rng.uniform(0, TAU)))
        # baby's breath between the roses
        pts = []
        for _ in range(16):
            a0 = rng.uniform(0, TAU)
            rr = rng.uniform(.42, .62)
            cc = np.array([rr * math.cos(a0), 1.08 + .18 * (1 - rr) + rng.uniform(0, .08), rr * math.sin(a0)])
            for _ in range(int(rng.integers(5, 10))):
                pts.append(cc + rng.normal(0, .028, 3))
        self.bb = np.array(pts)
        self.bb_k = rng.uniform(0, TAU, len(pts))
        # falling petals
        n = 16
        self.fall = dict(x=rng.uniform(-1.8, 1.8, n), y=rng.uniform(0, 1, n), z=rng.uniform(-.9, .9, n), k=rng.integers(1, 3, n),
                         p=rng.uniform(0, TAU, n), pal=np.zeros(n, int), s=rng.uniform(.7, 1.2, n))
        n = 90
        self.motes = dict(x=rng.uniform(0, W, n), y=rng.uniform(0, H, n), p=rng.uniform(0, TAU, n), s=rng.random(n))
        yy, xx = np.mgrid[0:H // 8, 0:W // 8]
        self.sx, self.sy = (xx + .5) * 8, (yy + .5) * 8

    # ------------------------------------------------------------ the bouquet's place in the world
    def _to_world(self, P):
        yaw, p = self.yaw, PITCH
        x, y, z = P[..., 0], P[..., 1] - LIFT, P[..., 2]
        x1 = x * math.cos(yaw) + z * math.sin(yaw)
        z1 = -x * math.sin(yaw) + z * math.cos(yaw)
        y2 = y * math.cos(p) - z1 * math.sin(p)
        z2 = y * math.sin(p) + z1 * math.cos(p)
        return np.stack([x1, y2, z2 + D], -1)

    def _turn(self, v):
        return self._to_world(v + np.array([0, LIFT, 0])) - np.array([0, 0, D])

    # ------------------------------------------------------------ pieces
    def _roses(self, add):
        """Every petal is a piece of a cup: small closed cups inside, wide open ones outside."""
        p = self.pet
        k = p['k']
        o = smooth(.3 + .28 * k, 2.4 + .28 * k, self.tau) * (1 - smooth(10.6 + .25 * k, 12.3 + .25 * k, self.tau))
        o = o + .05 * np.sin(np.pi * o)
        P1 = lambda a: a[:, None, None]
        u = np.linspace(0, 1, 26)[None, :, None]
        v = np.linspace(-1, 1, 30)[None, None, :]
        r = P1(p['r'])
        oo = P1(o)
        top = P1(p['thc']) + (P1(p['tho']) - P1(p['thc'])) * oo
        th = 2.05 + (top - 2.05) * u
        az = P1(p['phi']) + P1(p['alpha']) * (.55 + .45 * u) * v
        e1, e2, ax = p['e1'][:, None, None], p['e2'][:, None, None], p['a'][:, None, None]
        dirv = np.sin(th)[..., None] * (np.cos(az)[..., None] * e1 + np.sin(az)[..., None] * e2) + np.cos(th)[..., None] * ax
        R = P1(p['R']) * (.78 + .22 * oo) * (1 + .03 * np.sin(5 * v + P1(p['seed'])) * u)
        roll = 1 + .16 * r * oo * smooth(.65, 1, u) ** 2                     # the rims of the outer petals roll outwards
        centre = p['c'][:, None, None] - ax * (P1(p['R']) * .30)[..., None]
        P = self._to_world(centre + dirv * (R * roll)[..., None])
        nw = self._turn(dirv)
        x, y, z = project(P)
        face = np.abs((nw * LIGHT).sum(-1))
        rim = smooth(.78, 1., u) * (.4 + .6 * (1 - np.abs(v)))
        side = smooth(.75, 1., np.abs(v))
        sil = np.abs(nw[..., 2]) ** .7                                      # where we see a petal edge-on the rose ends: keep it dark
        b = (.25 + .40 * face + .36 * rim - .08 * side) * (.68 + .32 * r) * (.70 + .30 * self.light) * (.25 + .75 * smooth(.05, .5, u))
        b = b * (1 - .62 * r * (1 - sil)) * P1(self.tint[p['k']])
        pal = (P1(p['pal']) + 0 * (u + v)).astype(bool)
        col = np.where(pal[..., None], ramp(PINK, b), ramp(RED, b))
        size = np.clip(np.rint(9.2 * D / z), 8, 11)
        add(x, y, z, TONE[np.clip(b * 10.5 + 2, 5, 9).astype(int)], col, size)

    def _dome(self, add):
        """Deep shade inside the bouquet, so no gap between the roses shows the paper behind."""
        az = np.linspace(-math.pi, math.pi, 150)[:, None]
        el = np.linspace(.48, 1.50, 44)[None, :]
        dirv = np.stack([np.cos(el) * np.cos(az), np.sin(el) + 0 * az, np.cos(el) * np.sin(az)], -1)
        P = np.array([0., .50, 0.]) + dirv * .60
        x, y, z = project(self._to_world(P))
        nw = self._turn(dirv)
        lit = np.clip((nw * LIGHT).sum(-1), 0, 1)
        b = .10 + .10 * lit + 0 * az
        leafy = (np.sin(9 * az + 4 * el) > .55)
        col = np.where(leafy[..., None], ramp(GREEN, b + .05), ramp(RED, b + .06))
        add(x, y, z + .02, TONE[np.clip(b * 10 + 5, 6, 9).astype(int)], col, 10)

    def _paper(self, add):
        a = np.linspace(-math.pi, math.pi, 330)[:, None]
        s = np.linspace(0, 1, 100)[None, :]
        front = np.exp(-((((a + math.pi / 2) + math.pi) % TAU - math.pi) / .75) ** 2)
        top = 1 - .07 * np.abs(np.sin(3 * a + .4)) - .36 * front
        ss = s * top
        pleat = np.sin(15 * a) + 0 * s
        rr = (.12 + .64 * ss ** 1.05) * (1 + .035 * pleat * ss)
        P = np.stack([rr * np.cos(a), .02 + 1.00 * ss + 0 * a, rr * np.sin(a)], -1)
        out = unit(np.stack([np.cos(a) + 0 * s, -.45 + 0 * s + 0 * a, np.sin(a) + 0 * s], -1)
                   + .25 * np.stack([-np.sin(a) * np.cos(15 * a) + 0 * s, 0 * s + 0 * a, np.cos(a) * np.cos(15 * a) + 0 * s], -1))
        Pw = self._to_world(P)
        nw = self._turn(out)
        x, y, z = project(Pw)
        lit = (nw * LIGHT).sum(-1)
        seen_out = nw[..., 2] < 0
        b = np.where(seen_out, .34 + .40 * np.clip(lit, 0, 1), .22 + .20 * np.clip(-lit, 0, 1))
        b = b + .20 * smooth(.93, 1., s + 0 * a) * seen_out + .08 * (pleat > .6)
        b = b * (.75 + .25 * self.light)
        add(x, y, z, TONE[np.clip(b * 10 + 2, 4, 8).astype(int)], ramp(PAPER, b), np.clip(np.rint(8.8 * D / z), 8, 11))
        # the skirt below the bow
        s2 = np.linspace(0, 1, 40)[None, :]
        rr = .12 + .07 * s2 + .02 * np.sin(15 * a)
        P = np.stack([rr * np.cos(a), -.03 - .30 * s2 + 0 * a + .03 * np.sin(5 * a) * s2, rr * np.sin(a)], -1)
        nw = self._turn(np.stack([np.cos(a) + 0 * s2, .2 + 0 * s2 + 0 * a, np.sin(a) + 0 * s2], -1))
        x, y, z = project(self._to_world(P))
        b = (.28 + .36 * np.clip((nw * LIGHT).sum(-1), 0, 1) + .06 * (np.sin(15 * a) > .5)) * (nw[..., 2] < .1)
        add(x, y, z, TONE[np.clip(b * 10 + 2, 4, 8).astype(int)], ramp(PAPER, b), 10)

    def _stems(self, add):
        """Every rose stands on its own stem: down into the paper, through the bow, out at the bottom."""
        s = np.linspace(0, 1, 120)[:, None]
        ring = np.linspace(0, TAU, 6, endpoint=False)[None, :]
        for k, (base, end, thorn) in enumerate(self.stems):
            neck = np.array([end[0] * .25, 0., end[2] * .25])
            ctrl = np.array([base[0] * .55, .55, base[2] * .55])
            # a smooth path: rose -> neck (quadratic), then neck -> cut end (straight)
            up = s < .62
            t1 = np.clip(s / .62, 0, 1)
            t2 = np.clip((s - .62) / .38, 0, 1)
            P1 = (1 - t1) ** 2 * base + 2 * (1 - t1) * t1 * ctrl + t1 ** 2 * neck
            P2 = neck + (end - neck) * t2
            C = np.where(up, P1, P2)
            T = unit(np.gradient(C, axis=0))
            e1 = unit(np.cross(T, np.array([0., 0., 1.])))
            e2 = np.cross(T, e1)
            nrm = np.cos(ring)[..., None] * e1[:, None] + np.sin(ring)[..., None] * e2[:, None]
            P = C[:, None] + .017 * nrm
            x, y, z = project(self._to_world(P))
            nw = self._turn(nrm)
            lit = np.clip((nw * LIGHT).sum(-1), 0, 1)
            b = .20 + .42 * lit + .10 * (s > .985)
            col = ramp(GREEN, b) * (1 - (s > .985)[..., None] * .2) + ramp(PAPER, b) * ((s > .985)[..., None] * .2)
            add(x, y, z, TONE[np.clip(b * 10 + 1, 3, 8).astype(int)], col, np.clip(np.rint(8.2 * D / z), 7, 10))
            for th in thorn:                                                 # a few small thorns
                i = int(th * 119)
                tp = C[i] + .045 * e1[i] - .02 * T[i]
                q = np.linspace(0, 1, 6)[:, None]
                Q = C[i] + (tp - C[i]) * q
                x, y, z = project(self._to_world(Q))
                add(x, y, z, np.full(6, IDX['*']), ramp(GREEN, np.full(6, .5)), 7)

    def _leaves(self, add):
        u = np.linspace(0, 1, 40)[:, None]
        v = np.linspace(-1, 1, 15)[None, :]
        for base, d, L, Wd, k in self.leaves:
            side = unit(np.cross(d, np.array([0., 1., 0.])))
            nrm = np.cross(side, d)
            w = Wd * np.sin(np.pi * u) ** .8 * (1 + .06 * np.sin(u * 40))
            P = base + d * (L * u)[..., None] + side * (w * v)[..., None] + nrm * (.10 * v ** 2 * Wd - .12 * L * u ** 2)[..., None] \
                + np.array([0, -.10, 0]) * (u ** 2)[..., None] * (1 + .1 * math.sin(self.ph + k))
            x, y, z = project(self._to_world(P))
            nw = self._turn(nrm + 0 * P)
            lit = np.abs((nw * LIGHT).sum(-1))
            rib = (np.abs(v) < .1) + 0 * (u > 2)
            vein = (np.abs(np.abs(v) - (u * 4 % 1)) < .12) & ~rib
            b = .22 + .38 * lit + .14 * rib + .08 * vein + .10 * (np.abs(v) > .85)
            add(x, y, z, TONE[np.clip(b * 10, 1, 8).astype(int)], ramp(GREEN, b), np.clip(np.rint(8.4 * D / z), 7, 10))

    def _breath(self, add):
        P = self._to_world(self.bb)
        x, y, z = project(P)
        b = .65 + .25 * np.sin(3 * self.ph + self.bb_k) ** 2
        add(x, y, z - .02, np.where(b > .8, IDX['*'], IDX['o']), ramp(WHITE, b * (.7 + .3 * self.light)), 7)

    def _bow(self, add):
        """A satin band round the neck, two loops, a knot and two tails."""
        jobs = []
        t = np.linspace(0, TAU, 120)[:, None]
        w = np.linspace(-1, 1, 7)[None, :]
        z0 = 0 * t + 0 * w
        band = np.stack([.135 * np.cos(t) + z0, .045 * w + z0, .135 * np.sin(t) + z0], -1)
        jobs.append((band, np.stack([np.cos(t) + z0, z0, np.sin(t) + z0], -1)))
        for sg in (-1, 1):
            c = np.array([sg * .17, .03, -.16])
            pos = c + np.stack([sg * .15 * np.cos(t) + z0, .085 * np.sin(t) + z0, .02 * np.sin(t) + .05 * w + z0], -1)
            nrm = np.stack([np.cos(t) * sg + z0, np.sin(t) * 1.5 + z0, -.4 + z0], -1)
            jobs.append((pos, nrm))
            s = np.linspace(0, 1, 50)[:, None]
            z1 = 0 * s + 0 * w
            tail = np.stack([sg * (.03 + .20 * s) + .025 * w * np.cos(s * 4) + z1, -.02 - .55 * s + .02 * w + z1, -.15 + .04 * np.sin(s * 6) + .035 * w + z1], -1)
            jobs.append((tail, np.stack([np.sin(s * 4) * .5 + z1, z1, -1 + z1], -1)))
        knot = np.stack([.05 * np.cos(t) + z0, .02 + .05 * np.sin(t) * (.6 + .4 * w ** 2) + z0, -.17 + .02 * w + z0], -1)
        jobs.append((knot, np.stack([np.cos(t) * .5 + z0, np.sin(t) * .5 + z0, -1 + z0], -1)))
        for P, nrm in jobs:
            x, y, z = project(self._to_world(P))
            nw = self._turn(unit(nrm))
            lit = np.clip((nw * LIGHT).sum(-1), 0, 1)
            b = (.24 + .45 * lit + .45 * lit ** 12) * (.8 + .2 * self.light)
            add(x, y, z - .01, TONE[np.clip(b * 10, 1, 9).astype(int)], ramp(SATIN, b), np.clip(np.rint(8.4 * D / z), 7, 10))
        # the golden koi charm at the end of the right tail
        s, v = np.meshgrid(np.linspace(0, 1, 11), np.linspace(-1, 1, 5), indexing='ij')
        wide = np.interp(s, [0, .2, .55, .75, .82, 1], [.4, 1., .7, .25, .4, 1.1]) * .022
        swing = .3 * math.sin(2 * self.ph)
        P = np.stack([.25 + .09 * s * math.cos(swing) + 0 * v, -.62 - .09 * s * math.sin(swing) + wide * v, -.13 + 0 * s], -1)
        x, y, z = project(self._to_world(P))
        glint = math.exp(-((self.tau - 7.0) / .5) ** 2)
        b = (.55 + .25 * (1 - v ** 2) + .5 * glint) + 0 * s
        add(x, y, z - .03, TONE[np.clip(b * 9, 3, 9).astype(int)], ramp(GOLD, b * .9), 8)

    def _falling(self, add):
        f = self.fall
        yy = 2.4 - ((f['y'] + f['k'] * self.tau / PERIOD) % 1) * 4.0
        c = np.stack([f['x'] + .15 * np.sin(2 * self.ph + f['p']), yy, f['z'] + .1 * np.cos(2 * self.ph + f['p'])], -1)
        u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 7), indexing='ij')
        spin = f['p'][:, None, None] + 3 * self.ph * f['k'][:, None, None]
        L = .07 * f['s'][:, None, None]
        w = .05 * f['s'][:, None, None] * np.sin(np.pi * u) ** .6
        lx = L * u * np.cos(spin) - w * v * np.sin(spin)
        ly = L * u * np.sin(spin) + w * v * np.cos(spin)
        P = c[:, None, None] + np.stack([lx, ly, .02 * v ** 2 + 0 * lx], -1)
        x, y, z = project(P + np.array([0, 0, D]))
        b = (.45 + .30 * np.abs(np.cos(spin + u))) * (.9 + 0 * v)
        col = np.where(f['pal'][:, None, None, None].astype(bool), ramp(PINK, b), ramp(RED, b))
        add(x, y, z, np.full(np.shape(z), IDX['%']), col * .9, 7)

    # ------------------------------------------------------------ frame
    def _back(self):
        x, y = self.sx, self.sy
        img = np.zeros(x.shape + (3,)) + np.array([.016, .010, .014])
        d = np.hypot(x - CX, (y - CY + 60) * .9)
        img = img + (np.exp(-(d / 470) ** 2) * (.09 + .04 * self.light))[..., None] * np.array([1., .70, .62])
        img = img * np.clip(1 - .45 * (((x - W / 2) / (W * .8)) ** 2 + ((y - H * .45) / (H * .8)) ** 2), .3, 1)[..., None]
        small = pygame.surfarray.make_surface((np.clip(img, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
        pygame.transform.smoothscale(small, (W, H), self.surface)
        m = self.motes
        mx = m['x'] + 20 * np.sin(self.ph + m['p'])
        my = m['y'] + 25 * np.sin(2 * self.ph + m['p'] * 2)
        b = (.10 + .16 * np.sin(3 * self.ph + m['p'] * 4) ** 2) * (.5 + m['s'])
        self.glyphs.blit(self.surface, mx, my, np.where(m['s'] > .75, IDX['+'], IDX['.']), np.array([1., .86, .7]) * b[:, None], 8)

    def render(self, t):
        self.t = t % PERIOD
        self.tau, self.ph = (self.t + START) % PERIOD, TAU * self.t / PERIOD
        self.yaw = SWAY * math.sin(self.ph) + .08 * math.sin(2 * self.ph + 1)
        self.light = float(smooth(.5, 3.5, self.tau) * (1 - smooth(11.5, 14.0, self.tau)))
        self._back()
        jobs = []

        def add(x, y, z, ch, col, size):
            jobs.append((np.ravel(x), np.ravel(y), np.ravel(z), np.ravel(np.broadcast_to(ch, np.shape(z))),
                         np.broadcast_to(col, np.shape(z) + (3,)).reshape(-1, 3), np.ravel(np.broadcast_to(size, np.shape(z)))))
        self._paper(add)
        self._stems(add)
        self._leaves(add)
        self._dome(add)
        self._roses(add)
        self._breath(add)
        self._bow(add)
        self._falling(add)
        x = np.concatenate([j[0] for j in jobs])
        y = np.concatenate([j[1] for j in jobs])
        z = np.concatenate([j[2] for j in jobs])
        ch = np.concatenate([j[3] for j in jobs])
        col = np.concatenate([j[4] for j in jobs])
        size = np.concatenate([j[5] for j in jobs])
        o = np.argsort(-z, kind='stable')
        self.glyphs.blit(self.surface, x[o], y[o], ch[o], col[o], size[o])
        return self._finish()

    def _finish(self):
        pygame.transform.smoothscale(self.surface, self.low.get_size(), self.low)
        a = pygame.surfarray.array3d(self.low).astype(np.float32)
        a *= np.clip((a.max(-1, keepdims=True) - 90) / 150, 0, 1) * .6
        glow = pygame.surfarray.make_surface(a.astype(np.uint8))
        glow = pygame.transform.smoothscale(pygame.transform.smoothscale(glow, (W // 18, H // 18)), (W, H))
        self.surface.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)
        if self.show_title:
            for font, text, y, right, alpha in ((self.title_font, "MIDNIGHT GARDEN", 36, False, 225), (self.small_font, "No. 16  ROSE BOUQUET", 66, False, 175),
                                                (self.title_font, "pythonwsumy", 36, True, 225)):
                label = font.render(text, True, (250, 236, 222))
                label.set_alpha(alpha)
                self.surface.blit(label, (W - 44 - label.get_width() if right else 44, y))
        return self.surface


def main():
    pygame.init()
    info = pygame.display.Info()
    scale = min(1.0, (info.current_h - 90) / H)
    view = (int(W * scale), int(H * scale))
    screen = pygame.display.set_mode(view)
    pygame.display.set_caption("ROSE BOUQUET  |  ASCII")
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
                    pygame.image.save(scene.surface, str(out / f"rose_bouquet_{t:05.2f}.png"))
        dt = clock.tick(FPS) / 1000
        if not paused:
            t = (t + dt) % PERIOD
        frame = scene.render(t)
        screen.blit(pygame.transform.smoothscale(frame, view) if scale < 1 else frame, (0, 0))
        pygame.display.flip()


if __name__ == '__main__':
    main()
