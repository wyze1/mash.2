"""Haul of Worlds: nine scenes of 100 s each (15:00), drawn in a smooth cartoon style.
All characters and names are original: LUG, PIP, TALLY, the INKWELL, MAREN and DOT."""
import math
import numpy as np
import cv2
from base import *
from toon import *
from props import *
from dialog import DIALOG

PINK, CYAN, PURPLE = rgb(255, 70, 190), rgb(70, 225, 255), rgb(185, 100, 255)
NAVY, NAVY_SIDE = rgb(30, 33, 62), rgb(22, 24, 46)
GRASS_C, DIRT_C = rgb(95, 165, 80), rgb(120, 88, 60)
STONE, STONE_W = rgb(128, 124, 118), rgb(104, 100, 96)
GOLD, RED = rgb(245, 200, 60), rgb(190, 40, 50)
TEAL_P = rgb(50, 220, 210)
CAR_COLS = [rgb(255, 90, 90), rgb(90, 200, 255), rgb(255, 220, 70), rgb(205, 100, 255)]
BOOKS = [rgb(175, 55, 55), rgb(55, 95, 170), rgb(65, 140, 80), rgb(210, 175, 65), rgb(125, 65, 150), rgb(225, 125, 55)]
STARS = stars(2)


def K(*pts):
    """Keyframes: (t, x, y) stands on the floor (z = 1); (t, x, y, z) sets z."""
    return [(p[0], p[1], p[2], p[3] if len(p) > 3 else 1.0) for p in pts]


def offset(kf, dx, dy):
    return [(t, x + dx, y + dy, z) for (t, x, y, z) in kf]


# ------------------------------------------------------------------ set pieces
def walls(nx, ny, h, col, deco_x=None, deco_y=None):
    return [panel(0, 0, 0, ny, 1, 1 + h, col, 0.86, deco_x), panel(0, 0, nx, 0, 1, 1 + h, col, 0.68, deco_y)]


def lines_pattern(segs, col, th=2, glow=0.0):
    def fn(img, v):
        for (a, b) in segs:
            p, q = v.ip(*a), v.ip(*b)
            cv2.line(img, p, q, col, th, LA)
            if glow:
                for u in (0.2, 0.5, 0.8):
                    v.glow.append((p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, 10, col, glow))
    return fn


def neon_grid(x0, x1, y0, y1, step=6, col=rgb(60, 130, 210), glow=0.25):
    segs = [((x, y0, 1), (x, y1, 1)) for x in range(x0 + step, x1, step)] + [((x0, y, 1), (x1, y, 1)) for y in range(y0 + step, y1, step)]
    return lines_pattern(segs, col, 2, glow)


def tufts(x0, x1, y0, y1, n, seed, col=rgb(60, 120, 55), flowers=True):
    r = np.random.default_rng(seed)
    pts = [(r.uniform(x0, x1), r.uniform(y0, y1), r.random()) for _ in range(n)]
    fl = [rgb(240, 90, 90), rgb(250, 225, 80), rgb(250, 250, 250)]

    def fn(img, v):
        k = v.S / 38
        for (x, y, q) in pts:
            bx, by = v.p(x, y, 1)
            if flowers and q > 0.85:
                cv2.circle(img, (int(bx), int(by - 3 * k)), max(1, int(2.2 * k)), fl[int(q * 100) % 3], -1, LA)
                continue
            for dx in (-3, 0, 3):
                cv2.line(img, (int(bx), int(by)), (int(bx + dx * k), int(by - 6 * k)), col, 1, LA)
    return fn


def cracks(x0, x1, y0, y1, n, seed, col):
    r = np.random.default_rng(seed)
    segs = []
    for _ in range(n):
        x, y = r.uniform(x0, x1), r.uniform(y0, y1)
        for _ in range(3):
            nx, ny = x + r.uniform(-1.4, 1.4), y + r.uniform(-1.4, 1.4)
            nx, ny = min(max(nx, x0), x1), min(max(ny, y0), y1)
            segs.append(((x, y, 1), (nx, ny, 1)))
            x, y = nx, ny
    return lines_pattern(segs, col, 1)


def siding(nx, ny, h, col, along_x):
    def fn(img, v):
        for i in range(1, int(h * 3)):
            z = 1 + i / 3
            a = v.ip(0, 0, z)
            b = v.ip(nx, 0, z) if along_x else v.ip(0, ny, z)
            cv2.line(img, a, b, shade(col, .55 if along_x else .7), 1, LA)
    return fn


def bookshelf(x0, y0, x1, y1, h, seed):
    """Shelf of books painted on a back wall running from (x0, y0) to (x1, y1)."""
    r = np.random.default_rng(seed)
    L = math.hypot(x1 - x0, y1 - y0)
    rows = int(h / 0.9)
    books = []
    for row in range(rows):
        u = 0.1
        while u < L - 0.3:
            w = r.uniform(0.12, 0.25)
            books.append((row, u, w, r.uniform(0.45, 0.7), BOOKS[int(r.integers(0, 6))]))
            u += w + 0.02

    def fn(img, v):
        dx, dy = (x1 - x0) / L, (y1 - y0) / L
        for (row, u, w, hh, col) in books:
            z = 1 + row * 0.9 + 0.06
            a, b = (x0 + dx * u, y0 + dy * u), (x0 + dx * (u + w), y0 + dy * (u + w))
            cv2.fillPoly(img, [ipts([v.p(a[0], a[1], z), v.p(b[0], b[1], z), v.p(b[0], b[1], z + hh), v.p(a[0], a[1], z + hh)])], col, LA)
        for row in range(rows + 1):
            z = 1 + row * 0.9
            cv2.line(img, v.ip(x0, y0, z), v.ip(x1, y1, z), rgb(80, 55, 35), 3, LA)
    return fn


def neon_skyline(nx, ny, seed):
    r = np.random.default_rng(seed)
    out = []
    for x in np.arange(1.2, nx - 0.5, 3.4):
        h = r.uniform(3.5, 8)
        out += tower(float(x), 0.9, 0.85, h, [(z, PINK if r.random() < .5 else CYAN) for z in np.arange(0.8, h, 1.1) if r.random() < .7], 0)
    for y in np.arange(4.6, ny - 0.5, 3.4):
        h = r.uniform(3.5, 8)
        out += tower(0.9, float(y), 0.85, h, [(z, PINK if r.random() < .5 else CYAN) for z in np.arange(0.8, h, 1.1) if r.random() < .7], 0)
    return out


def glass_wall(x, y0, y1, z0, z1, col, alpha=0.45):
    def fn(img, v):
        pts = ipts([v.p(x, y0, z0), v.p(x, y1, z0), v.p(x, y1, z1), v.p(x, y0, z1)])
        ov = img.copy()
        cv2.fillPoly(ov, [pts], col, LA)
        cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)
        cv2.polylines(img, [pts], True, clamp(shade(col, 1.4)), 2, LA)
        for u in np.linspace(0.05, 0.95, 7):
            q = v.p(x, y0 + (y1 - y0) * u, (z0 + z1) / 2)
            v.glow.append((q[0], q[1], 26, col, 0.35))
    return prim(2, x, (y0 + y1) / 2 + 3, z0, fn)


def city_floor(nx, ny, lane=None):
    o = [slab(0, 0, nx, ny, 1, NAVY, NAVY_SIDE, neon_grid(0, nx, 0, ny))]
    if lane is not None:
        o.append(poly3([(0, lane - .6, 1), (nx, lane - .6, 1), (nx, lane + .6, 1), (0, lane + .6, 1)], rgb(18, 18, 28), layer=0))
        segs = [((x, lane, 1), (x + 1.1, lane, 1)) for x in np.arange(0.5, nx, 2.2)]
        o.append(prim(0, 0, 0, 1, lines_pattern(segs, rgb(240, 210, 70), 3)))
    return o


# ------------------------------------------------------------------ 1. the depot
def depot():
    brick = rgb(170, 100, 78)
    o = [slab(0, 0, 22, 18, 1, rgb(150, 152, 156), rgb(110, 112, 116))]
    stripes = [((x, 6, 1), (x + 1.1, 6, 1)) for x in range(3, 21, 2)] + [((x, 14, 1), (x + 1.1, 14, 1)) for x in range(3, 21, 2)]
    o.append(prim(0, 0, 0, 1, lines_pattern(stripes, rgb(245, 205, 50), 4)))
    o.append(disc(12, 9.5, 1.005, .9, rgb(128, 130, 134), layer=1))
    o.append(disc(6, 16, 1.005, .6, rgb(132, 134, 138), layer=1))
    o += walls(22, 18, 4.5, brick, siding(22, 18, 4.5, brick, False), siding(22, 18, 4.5, brick, True))
    o.append(panel(0.02, 7, 0.02, 12, 1, 4, rgb(30, 30, 36), 1.0))
    o.append(line3((8, 0.05, 5.2), (14, 0.05, 5.2), rgb(245, 205, 50), 6, layer=0))
    o += crate(3.6, 1.4) + crate(4.7, 1.6) + crate(16, 1.5, 1.1) + crate(17.3, 1.4)
    o += barrel(2.2, 15.2) + barrel(3.1, 15.8) + barrel(2.3, 16.4)
    return o


def garage_door(t, t_open):
    u = max(0, min(1, (t - t_open) / 1.8))
    if u >= 1: return []
    z0 = 1 + 3 * u

    def slats(img, v):
        for k in range(1, 8):
            z = z0 + (4 - z0) * k / 8
            cv2.line(img, v.ip(0.03, 7, z), v.ip(0.03, 12, z), rgb(80, 85, 92), 1, LA)
    return [panel(0.03, 7, 0.03, 12, z0, 4, rgb(120, 126, 134), 1.0, slats, layer=1)]


class S1(Scene):
    music = (60, "maj", 84, 0.3, False)

    def build(self):
        self.static = depot()
        self.actors["LUG"] = K((0, 1.0, 8.5), (7, 1.0, 8.5), (11, 7, 8.5), (50, 7, 8.5), (52, 7.5, 8.2), (76, 7.5, 8.2),
                               (82, 14.5, 12.6), (86, 15.5, 12.8))
        self.actors["PIP"] = K((0, 1.0, 10.5), (7.5, 1.0, 10.5), (10, 6, 11), (12, 8, 11), (14, 7.5, 10.5), (29, 7.5, 10.5),
                               (33, 9.5, 11.5), (36, 8.5, 10.8), (63, 8.5, 10.8), (63.5, 8.5, 10.8, 1.5), (64, 8.5, 10.8),
                               (76, 8.5, 10.8), (81, 15, 13.8), (86, 16, 13.6))
        self.hide = {"LUG": [(0, 6.2), (86.6, 999)], "PIP": [(0, 6.4), (86.4, 999)]}
        self.dialog += DIALOG["S1"]
        self.sfx += [(5, "door"), (87.5, "whoosh")]

    def cart_x(self, t):
        return 13.5 + (0.6 * (t - 88) ** 2 if t > 88 else 0)

    def dynamic(self, t):
        return cart(self.cart_x(t), 12, 1, t) + garage_door(t, 5)

    def camera(self, t):
        if t > 86:
            return -0.2, 34.0, (self.cart_x(t) + 1.3, 12.7, 1.5)
        if t < 7:
            return -0.2, 34.0, (5, 9.5, 1.5)
        return super().camera(t)

    def sky(self, t):
        return sky_gradient(lerp3(rgb(60, 80, 150), rgb(90, 140, 220), t / 100), lerp3(rgb(250, 170, 120), rgb(200, 220, 240), t / 100))

    def overlay(self, img, t):
        if t < 6:
            a = min(1, t / 0.8, (6 - t) / 0.8)
            center_text(img, "HAUL OF WORLDS", 220, 1.8, (255, 255, 255), 3, a)
            center_text(img, "a non-playable mashup", 265, 0.7, rgb(255, 200, 120), 1, a)


# ------------------------------------------------------------------ 2. the inkwell lab
class S2(Scene):
    chapter = ("CHAPTER ONE", "THE INKWELL LAB")
    music = (55, "min", 70, 0.2, True)
    dark = 0.3

    def build(self):
        wall = rgb(84, 74, 102)
        o = [slab(0, 0, 20, 16, 1, rgb(64, 58, 80), rgb(40, 36, 52))]
        o.append(disc(7.5, 10, 1.005, 2.6, rgb(110, 40, 50), rgb(160, 120, 60), layer=1))
        o += walls(20, 16, 4.5, wall, None, bookshelf(8.5, 0.02, 19.5, 0.02, 3.6, 4))
        o += [shadow(3.8, 3.8, 1.01, 2.0), cyl(3.8, 3.8, 1, 1.6, 1.4, rgb(56, 58, 70))]
        for (px, py) in ((2.2, 8), (4.8, 8)):
            o += [shadow(px, py, 1.01, .6), cyl(px, py, 1, .45, .25, rgb(70, 74, 86)), capsule(px, py, 1.2, .38, 1.4, rgb(120, 170, 220), 0.25)]
            o.append(line3((px, py - .3, 1.2), (3.8, 5.2, 1.4), rgb(40, 40, 50), 3))
        o += [shadow(7.5, 10, 1.01, 1.6)]
        for (lx, ly) in ((6.3, 9.3), (8.7, 9.3), (6.3, 10.7), (8.7, 10.7)):
            o.append(cyl(lx, ly, 1, .08, .85, rgb(110, 80, 50)))
        o.append(rbox(6, 9, 1.85, 3, 2, .15, rgb(160, 115, 70), rr=3))
        self.static = o
        self.actors["LUG"] = K((0, 17, 10), (4, 17, 10), (10, 13, 10), (26, 13, 10), (28, 12, 9.8), (66, 12, 9.8),
                               (71, 9.5, 7.2), (88, 9.5, 7.2), (90.5, 8.6, 8.3))
        self.actors["PIP"] = K((0, 17.5, 12.5), (4, 17.5, 12.5), (10, 13.5, 12), (21, 13.5, 12), (24, 9.6, 9.6), (30, 9.6, 9.6),
                               (30.3, 10.1, 10), (31, 9.6, 9.6), (36, 9.6, 9.6), (44, 16.8, 12.5), (49, 16.8, 12.5), (50, 13.8, 11.8),
                               (66, 13.8, 11.8), (70, 8.6, 6.2), (74, 6.2, 5.0), (77, 6.2, 5.0), (79, 8.4, 6.4), (88, 8.4, 6.4),
                               (90.5, 8.6, 8.7))
        self.hide = {"LUG": [(91, 999)], "PIP": [(91.2, 999)]}
        self.add_item("typewriter", K((0, 7.5, 9.6, 2)), [(25, 49, "PIP")], gone=49)
        self.hits.append((30.3, 300))
        self.banks.append((49, 1500))
        self.portals.append((80, 97, 8.6, 8.5, 1.02, "+z", PURPLE))
        self.dialog += DIALOG["S2"]
        self.sfx += [(77, "button"), (90.8, "enter"), (45, "whoosh")]

    def dynamic(self, t):
        k = 0.4 if t < 77 else 1.0 + 0.2 * math.sin(t * 7)
        o = [sphere(3.8, 3.8, 3.0, 0.95, rgb(150, 90, 220) if t < 77 else rgb(200, 120, 255), 0.5 * k),
             cyl(5.1, 4.4, 2.4, .2, .12, rgb(200, 40, 220), 0.6 if 76.5 < t < 78 else 0.15)]
        o += pad(16.8, 12.5, t) + cart(17.6, 13.4, 1, t)
        if 44 <= t < 59:
            u = (t - 44) / 15
            o += hush(14 - 11 * u, 2.9, 1, min(1, (t - 44) / 1.0, (59 - t) / 1.0), t)
        return o

    def lights(self, t):
        k = 0.55 if t < 77 else 0.95 + 0.05 * math.sin(t * 8)
        return [(3.8, 3.8, 3.5, 130, k), (16.8, 12.5, 1, 70, 0.6), (3.5, 8, 2, 70, 0.5), (7.5, 9.6, 2.4, 60, 0.4)]

    def overlay(self, img, t):
        if t > 91:
            a = min(1, (t - 91) / 1.5) * (1 if t < 97 else max(0, (99.4 - t) / 2.4))
            img[:] = (img.astype(np.float32) * (1 - a) + np.array(rgb(235, 215, 255), np.float32) * a).astype(np.uint8)


# ------------------------------------------------------------------ 3. velocity
def hover_car(x, y, z, col):
    return [shadow(x + .8, y + .4, 1.01, .7, .25), ellipsoid(x + .8, y + .4, z + .2, .8, .22, col),
            ellipsoid(x + .7, y + .4, z + .42, .4, .16, rgb(160, 225, 255)), sphere(x + 1.55, y + .4, z + .2, .07, rgb(255, 250, 200), 0.8)]


def cars_at(t, runs, lane_y, z=1.25, speed=9.0):
    out = []
    for (t0, col) in runs:
        x = -3 + speed * (t - t0)
        if -3 <= x <= 27: out += hover_car(x, lane_y - .4, z, col)
    return out


class S3(Scene):
    chapter = ("CHAPTER TWO", "VELOCITY")
    music = (62, "dor", 112, 0.7, False)
    bank_start = 1500

    def build(self):
        o = city_floor(24, 20, lane=13)
        o += neon_skyline(24, 20, 11)
        o += pedestal(6.5, 8.5, CYAN) + pedestal(10.5, 4.5, PINK)
        self.static = o
        self.cars = [(20, CAR_COLS[0]), (31, CAR_COLS[1]), (50.86, CAR_COLS[2]), (72, CAR_COLS[3]), (83, CAR_COLS[0])]
        self.actors["LUG"] = K((0, 12, 9, 7), (3, 12, 9), (37, 12, 9), (40, 6.5, 7.2), (41, 6.5, 7.2), (47, 9, 10.5),
                               (51, 10, 12.1), (53.2, 10, 12.1), (56, 11, 14.5), (64, 20.4, 16.5))
        self.actors["PIP"] = K((0, 13.5, 10.5, 8), (3.3, 13.5, 10.5), (35, 13.5, 10.5), (38, 10.5, 5.8), (39, 10.5, 5.8),
                               (42, 12, 8), (50, 16, 12), (55, 20.2, 16.5), (56, 20.2, 16.5), (58, 18, 14.4))
        self.add_item("core", K((0, 10.5, 4.5, 1.9)), [(39, 56, "PIP")], gone=56)
        self.add_item("vase", K((0, 6.5, 8.5, 1.9)), [(41, 65, "LUG")], gone=65)
        self.hits.append((52.5, 900))
        self.banks += [(56, 4000), (65, 5100)]
        self.haul.append((41, 65, "VASE", 6000, [(52.5, 900)]))
        self.arms["LUG"] = [(52.4, 53.2)]
        self.dialog += DIALOG["S3"]
        self.sfx += [(3, "thud"), (3.3, "thud")] + [(t0 + 2.5, "whoosh") for t0, _ in self.cars] + [(88, "beep")]

    def dynamic(self, t):
        o = cars_at(t, self.cars, 13) + pad(20.2, 16.5, t) + cart(21, 17.4, 1, t)
        if t > 87:
            o += drone(15 - 0.4 * (t - 87), 7, 4.5 + 0.2 * math.sin(t * 3), t)
        return o

    def sky(self, t):
        img = sky_gradient(rgb(30, 10, 60), rgb(170, 50, 140)).copy()
        draw_stars(img, STARS, t)
        return img


# ------------------------------------------------------------------ 4. lockdown
class S4(Scene):
    chapter = ("CHAPTER TWO, CONTINUED", "LOCKDOWN")
    music = (57, "min", 120, 0.8, False)
    dark = 0.4
    bank_start = 10600

    def build(self):
        o = city_floor(24, 20)
        o += neon_skyline(24, 20, 11)
        for (x, y) in [(9.5, 9.5), (10.6, 9.4), (4.5, 6.5)]:
            o += [shadow(x, y, 1.01, .7), rbox(x - .5, y - .5, 1, 1, 1, .9, rgb(95, 100, 118))]
        self.static = o
        self.actors["LUG"] = K((0, 19.5, 15.2), (6, 19.5, 15.2), (14, 11.6, 11.2), (42, 11.6, 11.2), (48, 6.5, 13.2), (56, 6.5, 13.2),
                               (66, 9, 13.2), (80, 18.5, 14.6), (95, 18.5, 14.6), (97.5, 18.5, 14.6, -6))
        self.actors["PIP"] = K((0, 20.5, 16.6), (6, 20.5, 16.6), (14, 11.8, 10.4), (42, 11.8, 10.4), (48, 6.5, 15.8), (56, 6.5, 15.8),
                               (66, 9, 15.8), (80, 18.5, 17.2), (95, 18.5, 17.2), (97.3, 18.5, 17.2, -6))
        self.add_item("engine", K((0, 6.5, 14.5, 1)), [(57, 81, "BOTH")], gone=81)
        self.banks.append((81, 12000))
        self.haul.append((57, 81, "GRAVITY ENGINE", 12000, []))
        self.drone_kf = K((0, 18, 4, 4.5), (14, 6, 4, 4.5), (26, 6, 11, 4.5), (38, 16, 11, 4.5), (50, 16, 4, 4.5),
                          (60, 8, 10, 4.5), (66, 9, 13, 4.5), (80, 17.5, 13.5, 4.5), (84, 17, 13, 4.5), (92, 12, 6, 6))
        self.shake += [(86, 90), (93.5, 97)]
        self.dialog += DIALOG["S4"]
        self.sfx += [(66, "alarm"), (70, "alarm"), (86, "rift"), (94, "thud"), (57, "thud")]

    def drone_pos(self, t):
        return path_info(self.drone_kf, t)[0]

    def dynamic(self, t):
        x, y, z = self.drone_pos(t)
        o = drone(x, y, z, t, 66 <= t < 82) + pad(19.8, 16.4, t)
        if t > 86:
            u = min(1, (t - 86) / 2.5)
            o.append(line3((12, 2, 1.01), (12, 2 + 18 * u, 1.01), PURPLE, 5, 0.8, layer=1))
        if t > 94:
            u = min(1, (t - 94) / 1.2)
            o.append(disc(18.6, 16, 1.01, 2.6 * u, rgb(10, 6, 20), PURPLE, 0.6))
        else:
            o += cart(21, 17.4, 1, t)
        return o

    def lights(self, t):
        x, y, z = self.drone_pos(t)
        return [(x, y, 1, 80, 0.9), (19.8, 16.4, 1, 60, 0.6), (12, 10, 1, 140, 0.5 if t > 86 else 0.0)]

    def post(self, img, t):
        x, y, z = self.drone_pos(t)
        sx, sy = self.project(x, y, 1)
        dx, dy = self.project(x, y, z)
        col = rgb(255, 60, 50) if 66 <= t < 82 else rgb(255, 240, 200)
        ov = img.copy()
        cv2.ellipse(ov, (int(sx), int(sy)), (70, 35), 0, 0, 360, col, -1, cv2.LINE_AA)
        cv2.fillConvexPoly(ov, np.array([(int(dx) - 8, int(dy)), (int(dx) + 8, int(dy)), (int(sx) + 68, int(sy)), (int(sx) - 68, int(sy))], np.int32), col)
        cv2.addWeighted(ov, 0.18, img, 0.82, 0, img)

    def sky(self, t):
        k = 0.5 + 0.5 * math.sin(t * 6) if 66 <= t < 82 else 0
        img = sky_gradient(lerp3(rgb(30, 10, 60), rgb(90, 10, 20), k), lerp3(rgb(120, 40, 110), rgb(200, 40, 40), k)).copy()
        draw_stars(img, STARS, t)
        return img


# ------------------------------------------------------------------ 5. the split
def castle_wall(x0, x1, y, h):
    o = [panel(x0, y, x1, y, 1, 1 + h, STONE_W, 0.7, layer=0)]
    for x in np.arange(x0 + 0.2, x1 - 0.5, 1.2):
        o.append(rbox(float(x), y, 1 + h, 0.6, 0.35, 0.5, STONE_W, rr=2))
    return o


class S5(Scene):
    chapter = ("CHAPTER THREE", "THE SPLIT")
    music = (59, "dor", 90, 0.35, False)
    bank_start = 22600

    def build(self):
        o = [slab(0, 0, 12, 18, 1, NAVY, NAVY_SIDE, neon_grid(0, 12, 0, 18)),
             slab(12, 0, 24, 18, 1, GRASS_C, DIRT_C, tufts(12.3, 24, 0.5, 18, 170, 5))]
        r = np.random.default_rng(5)
        for x in np.arange(1.2, 11, 3.4):
            h = r.uniform(3.5, 7.5)
            o += tower(float(x), 0.9, 0.85, h, [(z, PINK if r.random() < .5 else CYAN) for z in np.arange(0.8, h, 1.1)], 0)
        for y in np.arange(4.6, 17, 3.4):
            h = r.uniform(3.5, 7.5)
            o += tower(0.9, float(y), 0.85, h, [(z, CYAN if r.random() < .5 else PINK) for z in np.arange(0.8, h, 1.1)], 0)
        o += castle_wall(12.2, 24, 0, 4)
        o += tree(21, 4) + tree(22, 13, 1.1) + tree(16, 15.5, 0.9)
        o += [shadow(19.5, 12.5, 1.01, .5), cyl(19.5, 12.5, 1, .4, .9, STONE)]
        self.static = o
        self.actors["LUG"] = K((0, 16.5, 8.5, 7), (3, 16.5, 8.5), (12, 16.5, 8.5), (16, 13.6, 8.5), (17, 13.6, 8.5), (17.4, 14.4, 8.5),
                               (44, 14.4, 8.5), (49, 19.5, 11.3), (50, 19.5, 11.3), (58, 13.6, 9.5), (62.2, 13.6, 9.5), (62.6, 13.4, 9.5))
        self.actors["PIP"] = K((0, 7, 8.5, 8), (3.3, 7, 8.5), (12, 7, 8.5), (16, 11.1, 8.5), (17, 11.1, 8.5), (17.4, 10.3, 8.5), (52, 10.3, 8.5),
                               (58, 10.6, 9.5), (64, 10.6, 9.5), (76, 4.5, 14.5), (78, 4.5, 14.5), (80, 6, 12), (92, 7.2, 10.4))
        self.hide = {"PIP": [(94.3, 999)]}
        self.arms["LUG"] = [(62.5, 63.2)]
        gob = K((0, 19.5, 12.5, 1.9), (62.4, 19.5, 12.5, 1.9), (62.5, 13.6, 9.5, 2.3), (63, 12, 9.5, 4.2), (63.5, 10.6, 9.5, 2.1))
        self.add_item("goblet", gob, [(50, 62.5, "LUG"), (63.5, 77, "PIP")], gone=77)
        self.banks.append((77, 3000))
        self.portals.append((86, 97, 7.2, 10.4, 1.02, "+z", TEAL_P))
        self.dialog += DIALOG["S5"]
        self.sfx += [(3, "thud"), (3.3, "thud"), (17.1, "thud"), (35, "rift"), (62, "rift"), (62.5, "whoosh"), (63.5, "place"), (94.2, "enter")]

    def dynamic(self, t):
        o = pad(4.5, 14.5, t) + cart(5.4, 15.8, 1, t)
        off = 35 < t < 36.4 or 62 < t < 64.2
        if not off:
            o.append(glass_wall(12.05, 0, 18, 1, 5, rgb(170, 90, 255), 0.42 + 0.08 * math.sin(t * 4)))
        else:
            o.append(line3((12.05, 0, 1.02), (12.05, 18, 1.02), rgb(200, 140, 255), 3, 0.6, layer=1))
        return o

    def sky(self, t):
        if not hasattr(self, "_sky"):
            u = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
            v = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
            left = np.array(rgb(40, 15, 80), np.float32) * (1 - v) + np.array(rgb(160, 50, 140), np.float32) * v
            right = np.array(rgb(90, 140, 220), np.float32) * (1 - v) + np.array(rgb(255, 200, 130), np.float32) * v
            k = np.clip((u - 0.35) / 0.3, 0, 1)
            self._sky = (left * (1 - k) + right * k).astype(np.uint8)
        return self._sky

    def camera(self, t):
        yaw, S, tg = super().camera(t)
        return yaw, 31.0, tg

    def post(self, img, t):
        if 34.8 < t < 36.6 or 61.8 < t < 64.4:
            ov = img.copy()
            ov[:] = rgb(230, 210, 255)
            cv2.addWeighted(ov, 0.12, img, 0.88, 0, img)


# ------------------------------------------------------------------ 6. thornkeep
class S6(Scene):
    chapter = ("CHAPTER FOUR", "THORNKEEP")
    music = (52, "min", 76, 0.3, True)
    dark = 0.45
    bank_start = 25600

    def build(self):
        o = [slab(0, 0, 22, 18, 1, STONE, rgb(90, 88, 84), cracks(0, 22, 0, 18, 26, 9, shade(STONE, .8)))]
        o += walls(22, 18, 5, STONE_W)
        for x in np.arange(0.4, 21.5, 1.3): o.append(rbox(float(x), 0, 6, .65, .35, .5, STONE_W, rr=2))
        for y in np.arange(1.0, 17.5, 1.3): o.append(rbox(0, float(y), 6, .35, .65, .5, STONE_W, rr=2))
        for x0 in (5, 11, 17):
            o.append(poly3([(x0, 0.03, 5.4), (x0 + 1.1, 0.03, 5.4), (x0 + 1.1, 0.03, 3.0), (x0 + .55, 0.03, 2.6), (x0, 0.03, 3.0)], RED, layer=0, edge=GOLD))
            o.append(sphere(x0 + .55, 0.05, 4.4, .18, GOLD, layer=0))
        o += [shadow(1.8, 9.5, 1.01, 1.0), rbox(1.0, 8.6, 1, .5, 1.8, 2.4, GOLD, rr=4), rbox(1.5, 8.8, 1, 1.1, 1.4, .5, RED, rr=4)]
        self.static = o
        self.torches = [(3, .35), (8.5, .35), (14, .35), (20, .35), (.35, 5), (.35, 13)]
        self.actors["LUG"] = K((0, 17, 8), (12, 17, 8), (26, 3.7, 9.5), (36, 3.7, 9.5), (44, 8.6, 5.3), (65, 8.6, 5.3), (68, 12, 8.5), (80, 18.5, 14.5))
        self.actors["PIP"] = K((0, 12, 6), (52, 12, 6), (55, 10.2, 4.6), (63, 10.2, 4.6), (64, 9.6, 4.0), (65, 9.6, 4.0), (70, 13, 9.5), (80, 19.5, 15.5))
        self.hide = {"PIP": [(0, 52)]}
        self.knight_kf = K((0, 8, 12), (30, 8, 12), (30.01, 6.5, 9.6), (40, 6.5, 9.6), (40.01, 6, 6.6), (59, 6, 6.6), (66, 7.4, 5.8),
                           (84, 14.5, 11.5))
        self.add_item("crown", K((0, 2.2, 9.5, 1.5)), [(27, 81, "LUG")], gone=81)
        self.add_item("chest", K((0, 8.5, 3.6, 1)), [(65, 82, "PIP")], gone=82)
        self.banks += [(81, 8000), (82, 3000)]
        self.portals.append((50, 56, 12, 6, 1.02, "+z", TEAL_P))
        self.shake.append((87, 95))
        self.dialog += DIALOG["S6"]
        self.sfx += [(30, "thud"), (40, "thud"), (52, "enter")] + [(60 + 1.2 * i, "thud") for i in range(18)] + [(89, "roar")]

    def dynamic(self, t):
        p, h, mv = path_info(self.knight_kf, t)
        o = knight(p[0], p[1], p[2], h[0], h[1], t * 6, mv) + pad(19, 15, t) + cart(19.6, 16.2, 1, t)
        for (x, y) in self.torches: o += torch(x, y, 3, t)
        return o

    def lights(self, t):
        out = [(x, y, 3.6, 80, 0.85 + 0.15 * math.sin(t * 9 + x)) for (x, y) in self.torches]
        out.append((19, 15, 1, 60, 0.6))
        if 50 <= t <= 56: out.append((12, 6, 1, 80, 0.9))
        return out

    def sky(self, t):
        return sky_gradient(rgb(20, 22, 50), rgb(90, 60, 90))


# ------------------------------------------------------------------ 7. the book wyrm
class S7(Scene):
    chapter = ("CHAPTER FIVE", "THE BOOK WYRM")
    music = (50, "min", 126, 0.85, False)
    dark = 0.38
    bank_start = 36600
    NSEG = 11

    def build(self):
        wood = rgb(152, 112, 74)
        planks = [((0, y, 1), (24, y, 1)) for y in np.arange(0.7, 20, 0.7)]
        o = [slab(0, 0, 24, 20, 1, wood, rgb(110, 78, 50), lines_pattern(planks, shade(wood, .82), 1))]
        o += walls(24, 20, 5.5, rgb(95, 64, 42), bookshelf(0.02, 0.5, 0.02, 19.5, 5, 7), bookshelf(0.5, 0.02, 23.5, 0.02, 5, 8))
        o += [shadow(12.5, 10.5, 1.01, .6), cyl(12.5, 10.5, 1, .28, .8, rgb(110, 75, 45)), rbox(11.95, 10.05, 1.8, 1.1, .9, .18, rgb(130, 90, 55), rr=3)]
        self.static = o
        self.candles = [(4, 4), (18, 3), (3, 15), (9, 18), (22, 9)]
        self.actors["LUG"] = K((0, 21.5, 15), (6, 17, 13), (28, 17, 13), (32, 16.5, 12.5), (38, 16.5, 12.5), (45, 13.8, 10.5), (70, 13.8, 10.5),
                               (82, 19.2, 16.2))
        self.actors["PIP"] = K((0, 22, 17), (6, 18, 14.8), (24, 18, 14.8), (28, 14.6, 10.4), (31, 14.6, 10.4), (34, 15.2, 10),
                               (37, 15.5, 14), (40, 10, 15.8), (43, 6.6, 12), (46, 7.6, 6.4), (49, 13, 4.6), (52, 17.4, 8),
                               (55, 16.4, 13.2), (58, 11, 15.8), (61, 7.6, 14.4), (63.5, 6.4, 15), (65.4, 5.9, 15), (66.2, 5, 15, 2),
                               (67, 4.1, 15.1), (68.5, 3.6, 15.4), (72, 6, 17.5), (84, 20.5, 17.2))
        self.add_item("draft", K((0, 12.5, 10.5, 1.98)), [(46, 85, "LUG")], gone=85)
        self.banks.append((85, 9000))
        self.portals.append((62, 74, 5, 15, 1.02, "+z", PURPLE))
        self.shake += [(32, 34.5), (67.5, 69.5)]
        self.dialog += DIALOG["S7"]
        self.sfx += [(30.5, "thud"), (32, "roar"), (66.2, "whoosh"), (67.6, "roar"), (68.3, "enter")]

    def ring(self, i, t):
        a = i / self.NSEG * 2 * math.pi
        br = 0.08 * math.sin(t * 1.5 + i)
        return (12.5 + (2.4 + br) * math.cos(a), 10.5 + (2.4 + br) * math.sin(a), 1.0)

    def head(self, t):
        p, _, _ = self.pos("PIP", t - 1.4)
        return (p[0], p[1], p[2] + 0.4)

    def seg(self, i, t):
        r = self.ring(i, t)
        if t < 32: return r
        if t < 34:
            k = (t - 32) / 2
            return (r[0], r[1], 1.0 + 0.8 * math.sin(k * math.pi))
        tr = self.head(t - i * 0.32)
        k = min(1, (t - 34) / 2.0)
        return tuple(lerp(r[m], tr[m], k) for m in range(3))

    def dynamic(self, t):
        o = pad(19.8, 16.5, t) + cart(21.2, 17.6, 1, t)
        for (x, y) in self.candles: o += candle(x, y, t)
        for i in range(self.NSEG - 1, -1, -1):
            if t >= 67.6 + i * 0.32: continue
            x, y, z = self.seg(i, t)
            if i == 0:
                o.append(shadow(x, y, 1.01, .7))
                o.append(sphere(x, y, z + .55, .55, rgb(120, 60, 90)))
                awake = t > 32

                def face(img, v, x=x, y=y, z=z, awake=awake):
                    c = v.p(x, y, z + .6)
                    R = v.R(.55)
                    col = rgb(255, 230, 70) if awake else rgb(90, 70, 50)
                    for sd in (-1, 1):
                        cv2.ellipse(img, (int(c[0] + sd * R * .35), int(c[1] - R * .1)), (max(2, int(R * .16)), max(2, int(R * (.2 if awake else .05)))), 0, 0, 360, col, -1, LA)
                        if awake: v.glow.append((c[0] + sd * R * .35, c[1] - R * .1, R * .3, col, 0.7))
                    cv2.ellipse(img, (int(c[0]), int(c[1] + R * .45)), (int(R * .5), int(R * .18)), 0, 0, 180, rgb(250, 245, 230), 2, LA)
                o.append(prim(2, x + .01, y + .01, z + .3, face))
            else:
                col = BOOKS[i % 6]
                o.append(shadow(x, y, 1.01, .5))
                o.append(rbox(x - .42, y - .3, z, .84, .6, .62, col, rr=3))
                o.append(rbox(x - .38, y - .26, z + .14, .8, .56, .34, rgb(245, 238, 215), rr=2, out=False))
        return o

    def lights(self, t):
        out = [(x, y, 1.5, 75, 0.8 + 0.2 * math.sin(t * 11 + x)) for (x, y) in self.candles]
        out.append((19.8, 16.5, 1, 60, 0.6))
        if 62 <= t <= 74: out.append((5, 15, 1, 90, 0.9))
        return out

    def sky(self, t):
        return sky_gradient(rgb(20, 14, 10), rgb(50, 36, 26))


# ------------------------------------------------------------------ 8. both worlds at once
class S8(Scene):
    chapter = ("FINAL CHAPTER", "BOTH WORLDS AT ONCE")
    music = (62, "min", 132, 0.9, False)
    bank_start = 45600

    def build(self):
        r = np.random.default_rng(21)
        self.blobs = [(r.uniform(0, 24), r.uniform(0, 20), r.uniform(1.2, 3.0), r.uniform(0, 6.28), r.uniform(0.6, 1.4)) for _ in range(34)]
        self.static = [slab(0, 0, 24, 20, 1, NAVY, NAVY_SIDE, neon_grid(0, 24, 0, 20))]
        self.pillars = [(3, 2), (8, 1.2), (14, 2), (20, 1.2), (1.2, 7), (2, 12), (1.2, 17)]
        M = K((0, 5.5, 14.8, 6.5), (3, 5.5, 14.8), (30, 5.5, 14.8), (36, 12.5, 9.5), (40, 12.5, 9.5), (49, 16, 9.5),
              (51.5, 16, 9.5), (58, 16, 12.2), (59.5, 16, 12.6), (66, 18, 14.2), (69.5, 18, 14.2), (76, 20.6, 16.4), (100, 20.6, 16.4))
        self.actors["LUG"] = offset(M, 0, -1.3)
        self.actors["PIP"] = offset(M, 0, 1.3)
        path = [(12.5, 9.5), (16, 9.5), (16, 12.6), (18, 14.2), (20.6, 16.4)]
        cand = []
        for _ in range(60):
            x, y = r.uniform(1, 23), r.uniform(1, 19)
            if min(math.hypot(x - px, y - py) for px, py in path) > 3.2 and math.hypot(x - 5.5, y - 14.8) > 2:
                cand.append((x, y))
        self.holes = [(40 + 52 * i / len(cand), x, y) for i, (x, y) in enumerate(cand)]
        for (th, x, y) in self.holes: self.puff(th, x, y, 1.1, rgb(120, 110, 140), 8, 1.2)
        self.add_item("heart", K((0, 12.5, 9.5, 2)), [(38, 79, "BOTH")], gone=79)
        hits = [(50, 3000), (58, 5500), (68, 4000), (76, 3088)]
        self.hits += hits
        self.haul.append((38, 79, "HEART", 20000, hits))
        self.banks.append((79, 4412))
        self.car = [(56.42, CAR_COLS[1])]
        self.shake += [(40, 43), (49.8, 51), (57.8, 59), (67.8, 69), (75.8, 76.6), (85, 95)]
        self.dialog += DIALOG["S8"]
        self.sfx += [(3, "thud"), (3.3, "thud"), (40, "rift"), (48.5, "whoosh"), (50, "thud"), (57.5, "whoosh"),
                     (68, "thud"), (76, "thud"), (85, "rift"), (88, "rift")]

    def dynamic(self, t):
        o = []
        for (x, y, rr, ph, sp) in self.blobs:
            k = max(0.0, math.sin(t * sp * 0.9 + ph))
            if k > 0.05:
                o.append(disc(x, y, 1.004, rr * k, GRASS_C, None, layer=1))
        for (th, x, y) in self.holes:
            if t >= th:
                u = min(1, (t - th) / 1.5)
                o.append(disc(x, y, 1.006, 1.3 * u, rgb(8, 5, 16), PURPLE, 0.3))
        neon = int(t / 3.5) % 2 == 0
        for (x, y) in self.pillars:
            if neon: o += tower(x, y, .7, 4.5, [(z, PINK) for z in (1, 2.2, 3.4)], t)
            else: o += [cyl(x, y, 1, .7, 4.5, STONE), sphere(x, y, 5.8, .5, STONE)]
        o += [shadow(12.5, 9.5, 1.01, .6), cyl(12.5, 9.5, 1, .45, 1.0, rgb(70, 60, 95), top=rgb(150, 90, 210))]
        o += pad(20.6, 16.4, t) + cart(21.6, 18, 1, t) + cars_at(t, self.car, 12, 2.0, 12.0)
        if 48.6 <= t < 50:
            z = 1.5 + 9 * (1 - ((t - 48.6) / 1.4) ** 2)
            o.append(sphere(17.5, 7.5, z, .5, STONE))
        elif t >= 50:
            o += [shadow(17.5, 7.5, 1.01, .6), sphere(17.5, 7.5, 1.5, .5, STONE)]
        return o

    def sky(self, t):
        if int(t / 1.5) % 2:
            img = sky_gradient(rgb(40, 15, 80), rgb(170, 50, 140)).copy()
            draw_stars(img, STARS, t)
            return img
        return sky_gradient(rgb(90, 140, 220), rgb(255, 200, 130))

    def overlay(self, img, t):
        if t > 92:
            a = min(1, (t - 92) / 4)
            img[:] = (img.astype(np.float32) * (1 - a) + 255 * a).astype(np.uint8)


# ------------------------------------------------------------------ 9. back at the depot
class S9(Scene):
    chapter = ("EPILOGUE", "BACK AT THE DEPOT")
    music = (60, "maj", 92, 0.35, False)
    bank_start = 50012

    def build(self):
        self.static = depot()
        self.actors["LUG"] = K((0, 15, 12.6), (9.5, 15, 12.6), (12, 11, 10), (40, 11, 10), (84, 11, 10), (85, 11, 10, 0.85), (100, 11, 10, 0.85))
        self.actors["PIP"] = K((0, 15.5, 13.6), (9.5, 15.5, 13.6), (12, 12, 11.8), (39, 12, 11.8), (39.4, 12, 11.8, 1.7),
                               (39.8, 12, 11.8), (40.2, 12, 11.8, 1.7), (40.6, 12, 11.8), (100, 12, 11.8))
        self.hide = {"LUG": [(0, 9.5)], "PIP": [(0, 9.7)]}
        self.writers = {"MAREN": K((26, 15, 13.2), (30, 13.4, 14.4), (100, 13.4, 14.4)),
                        "DOT": K((27, 15.5, 13.5), (31, 14.6, 15.2), (100, 14.6, 15.2))}
        self.dialog += DIALOG["S9"]
        self.sfx += [(1, "whoosh"), (9.5, "place"), (26, "place"), (70, "button"), (85, "thud")]

    def quota_at(self, t):
        return 75000 if t >= 70 else QUOTA

    def cart_x(self, t):
        u = min(1, t / 8)
        return 13.5 + 12 * (1 - u) ** 2

    def dynamic(self, t):
        o = cart(self.cart_x(t), 12, 1, t)
        cols = {"MAREN": (rgb(225, 95, 135), rgb(60, 60, 95), rgb(225, 180, 145), rgb(45, 32, 30)),
                "DOT": (rgb(245, 205, 75), rgb(70, 115, 85), rgb(190, 140, 105), rgb(205, 120, 60))}
        for n, kf in self.writers.items():
            if t < kf[0][0]: continue
            p, h, mv = path_info(kf, t)
            sh, pa, sk, ha = cols[n]
            o += humanoid(p[0], p[1], p[2], h[0] if mv else -1, h[1] if mv else -0.6, t * 14, mv, sh, pa, sk, ha)
        return o

    def sky(self, t):
        img = sky_gradient(rgb(90, 150, 230), rgb(200, 225, 245)).copy()
        cv2.circle(img, (int(W * .8), 90), 30, rgb(255, 240, 170), -1, LA)
        cv2.circle(img, (int(W * .8), 90), 22, rgb(255, 250, 220), -1, LA)
        return img

    def final(self, img, t):
        if t > 88.5:
            a = min(1, (t - 88.5) / 2.5)
            ov = img.copy()
            cv2.rectangle(ov, (0, 0), (W, H), (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.65 * a, img, 1 - 0.65 * a, 0, img)
            for tx, sc, y in [("HAUL OF WORLDS", 1.5, 150), ("a non-playable mashup", .7, 190),
                              ("starring LUG, PIP and TALLY", .6, 250), ("with MAREN, DOT and the INKWELL", .6, 280),
                              ("music and effects synthesised in Python", .6, 330), ("rendered with NumPy, OpenCV and FFmpeg", .6, 360)]:
                center_text(img, tx, y, sc, (255, 255, 255), 2 if sc > 1 else 1, a)


SCENES = [S1, S2, S3, S4, S5, S6, S7, S8, S9]
