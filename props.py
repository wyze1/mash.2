"""Characters and props for Haul of Worlds, all original designs, built from smooth shapes."""
import math
import cv2
import numpy as np
from engine import rgb, shade
from toon import *

INK = rgb(25, 22, 30)


# ------------------------------------------------------------------ hauler bots
def robot(x, y, z, hx, hy, t, mv, body, s=1.0, arms=0.0):
    n = math.hypot(hx, hy) or 1.0
    hx, hy = hx / n, hy / n
    px, py = -hy, hx
    bob = 0.035 * math.sin(t * 16) if mv else 0.012 * math.sin(t * 3)
    out = [shadow(x, y, z + 0.01, 0.42 * s)]
    out.append(ellipsoid(x, y, z + 0.12 * s, 0.36 * s, 0.11 * s, rgb(45, 45, 52)))
    out.append(ellipsoid(x, y, z + 0.46 * s + bob, 0.36 * s, 0.31 * s, body))
    hz = z + 0.93 * s + bob
    head = rgb(228, 230, 236)
    out.append(sphere(x, y, hz, 0.27 * s, head))

    def visor(img, v):
        c = v.p(x, y, hz)
        f = v.p(x + hx, y + hy, hz)
        ex, ey = f[0] - c[0], f[1] - c[1]
        L = math.hypot(ex, ey) or 1
        ex, ey = ex / L, ey / L
        if ey < -0.35: return
        R = v.R(0.27 * s)
        vx, vy = c[0] + ex * R * 0.38, c[1] + R * 0.08 + ey * R * 0.15
        cv2.ellipse(img, (int(vx), int(vy)), (int(R * 0.62), int(R * 0.36)), 0, 0, 360, INK, -1, LA)
        blink = (t % 3.7) < 0.12
        for side in (-1, 1):
            ox = vx + side * R * 0.27
            if blink:
                cv2.line(img, (int(ox - R * .1), int(vy)), (int(ox + R * .1), int(vy)), rgb(140, 240, 255), 2, LA)
            else:
                cv2.ellipse(img, (int(ox), int(vy)), (max(1, int(R * .11)), max(1, int(R * .17))), 0, 0, 360, rgb(140, 240, 255), -1, LA)
                v.glow.append((ox, vy, R * .25, rgb(120, 220, 255), 0.6))
    out.append(prim(2, x + hx * 0.05, y + hy * 0.05, hz + 0.05, visor))
    out.append(line3((x, y, hz + 0.24 * s), (x, y, hz + 0.5 * s), rgb(80, 80, 90), 2))
    blink = 1.0 if int(t * 2) % 2 else 0.5
    out.append(sphere(x, y, hz + 0.55 * s, 0.06 * s, shade(rgb(255, 90, 70), 0.6 + 0.4 * blink), 0.5 * blink))
    hz2 = z + (1.18 if arms else 0.42) * s + bob
    for sd in (-1, 1):
        hxp, hyp = x + sd * px * 0.42 * s, y + sd * py * 0.42 * s
        out.append(line3((x + sd * px * 0.3 * s, y + sd * py * 0.3 * s, z + 0.5 * s + bob), (hxp, hyp, hz2), rgb(90, 90, 100), max(2, int(3 * s))))
        out.append(sphere(hxp, hyp, hz2, 0.09 * s, rgb(90, 92, 104)))
    return out


# ------------------------------------------------------------------ loot
def loot(kind, x, y, z, t):
    o = [shadow(x, y, z + 0.01, 0.3)] if z < 1.2 else []
    if kind == "typewriter":
        o += [rbox(x - .32, y - .22, z, .64, .44, .2, rgb(50, 70, 60)),
              poly3([(x - .2, y + .05, z + .2), (x + .2, y + .05, z + .2), (x + .2, y + .05, z + .5), (x - .2, y + .05, z + .5)], rgb(250, 248, 238), edge=rgb(180, 180, 170))]
    elif kind == "vase":
        g = rgb(110, 235, 255)
        o += [ellipsoid(x, y, z + .25, .24, .25, g, 0.7), cyl(x, y, z + .45, .1, .2, shade(g, .9), 0.4)]
    elif kind == "core":
        o += [cyl(x, y, z, .2, .18, rgb(70, 74, 96)), sphere(x, y, z + .38, .2, rgb(255, 80, 200), 0.9)]
    elif kind == "engine":
        o += [rbox(x - .55, y - .32, z, 1.1, .64, .45, rgb(100, 106, 120)), sphere(x, y, z + .55, .22, rgb(255, 160, 40), 1.0)]
    elif kind == "goblet":
        gold = rgb(245, 200, 60)
        o += [cyl(x, y, z, .14, .05, gold), cyl(x, y, z + .05, .04, .16, gold, out=False), cyl(x, y, z + .21, .17, .2, gold, top=rgb(140, 30, 50))]
    elif kind == "crown":
        gold = rgb(250, 205, 60)
        o.append(cyl(x, y, z, .25, .16, gold, top=rgb(120, 20, 40), out=True))
        for a in range(5):
            th = a / 5 * 2 * math.pi
            o.append(sphere(x + .22 * math.cos(th), y + .22 * math.sin(th), z + .22, .05, gold))
        o.append(sphere(x + .18, y + .18, z + .08, .05, rgb(230, 30, 60), 0.5))
    elif kind == "chest":
        o += [rbox(x - .35, y - .25, z, .7, .5, .32, rgb(130, 82, 44)), ellipsoid(x, y, z + .36, .37, .12, rgb(150, 95, 50)),
              line3((x - .36, y + .26, z + .3), (x + .36, y + .26, z + .3), rgb(240, 195, 60), 3)]
    elif kind == "draft":
        o += [rbox(x - .3, y - .22, z, .6, .44, .26, rgb(246, 240, 226)), line3((x - .31, y + .23, z + .13), (x + .31, y + .23, z + .13), rgb(150, 80, 220), 3)]
    elif kind == "heart":
        k = 1 + 0.06 * math.sin(t * 4)
        g = rgb(205, 120, 255)

        def gem(img, v):
            c = v.p(x, y, z + 0.5)
            R = v.R(0.42 * k)
            top = [(c[0] - R, c[1] - R * .2), (c[0] - R * .5, c[1] - R * .75), (c[0] + R * .5, c[1] - R * .75), (c[0] + R, c[1] - R * .2)]
            tip = (c[0], c[1] + R * 1.1)
            cv2.fillPoly(img, [ipts(top + [tip])], shade(g, .6), LA)
            cv2.fillPoly(img, [ipts([top[0], top[1], (c[0], c[1] - R * .2), tip])], g, LA)
            cv2.fillPoly(img, [ipts([top[1], top[2], (c[0], c[1] - R * .2)])], clamp(shade(g, 1.3)), LA)
            cv2.polylines(img, [ipts(top + [tip])], True, shade(g, .3), 2, LA)
            v.glow.append((c[0], c[1], R * 1.8, g, 1.0))
        o.append(prim(2, x, y, z, gem))
    return o


# ------------------------------------------------------------------ vehicles and machines
def cart(x, y, z, t):
    bob = 0.05 * math.sin(t * 3)
    body = rgb(70, 125, 80)
    o = [shadow(x + 1.3, y + .75, z + .01, 1.5)]
    for dx in (0.45, 2.1):
        for dy in (0.05, 1.45):
            o.append(ellipsoid(x + dx, y + dy, z + .22, .24, .2, rgb(40, 40, 46)))
    o.append(rbox(x, y, z + .3 + bob, 2.6, 1.5, .75, body, rr=5))
    o.append(rbox(x + 1.75, y + .12, z + 1.05 + bob, .78, 1.26, .55, shade(body, 1.15), rr=4))
    o.append(line3((x + .05, y + 1.52, z + .7 + bob), (x + 2.55, y + 1.52, z + .7 + bob), rgb(250, 205, 50), 4))
    o.append(sphere(x + .7, y + .75, z + 1.2 + bob, .2, rgb(120, 255, 130), 0.8))
    return o


def drone(x, y, z, t, alarm=False):
    eye = rgb(255, 50, 40) if alarm or int(t * 3) % 2 else rgb(200, 40, 40)
    o = [sphere(x, y, z, .38, rgb(60, 64, 78))]
    for dx, dy in ((-.55, -.55), (.55, -.55), (-.55, .55), (.55, .55)):
        o.append(line3((x, y, z + .1), (x + dx, y + dy, z + .3), rgb(90, 90, 100), 2))
        spin = int(t * 30) % 2
        o.append(disc(x + dx, y + dy, z + .32, .28, rgb(170, 175, 190) if spin else rgb(120, 125, 140), layer=2))
    o.append(sphere(x + .2, y + .3, z - .05, .11, eye, 0.9))
    return o


def humanoid(x, y, z, hx, hy, t, mv, shirt, pants, skin, hair, s=1.0):
    n = math.hypot(hx, hy) or 1.0
    hx, hy = hx / n, hy / n
    px, py = -hy, hx
    sw = math.sin(t) * 0.18 if mv else 0
    o = [shadow(x, y, z + .01, .35 * s)]
    for sd in (-1, 1):
        o.append(capsule(x + sd * px * .12 * s + hx * sw * sd, y + sd * py * .12 * s + hy * sw * sd, z, .1 * s, .62 * s, pants))
    o.append(capsule(x, y, z + .55 * s, .22 * s, .7 * s, shirt))
    for sd in (-1, 1):
        o.append(capsule(x + sd * px * .3 * s - hx * sw * sd, y + sd * py * .3 * s - hy * sw * sd, z + .6 * s, .07 * s, .55 * s, skin))
    o.append(sphere(x, y, z + 1.42 * s, .2 * s, skin))
    o.append(ellipsoid(x - hx * .03, y - hy * .03, z + 1.53 * s, .21 * s, .12 * s, hair))
    return o


def knight(x, y, z, hx, hy, t, mv):
    steel = rgb(160, 165, 178)
    o = humanoid(x, y, z, hx, hy, t, mv, steel, shade(steel, .8), shade(steel, .9), shade(steel, 1.05), 1.12)

    def slit(img, v):
        c = v.p(x, y, z + 1.6)
        R = v.R(.2)
        cv2.line(img, (int(c[0] - R * .55), int(c[1])), (int(c[0] + R * .55), int(c[1])), INK, 3, LA)
    o.append(prim(2, x + .01, y + .01, z + 1.4, slit))
    o.append(ellipsoid(x, y, z + 1.85, .08, .18, rgb(200, 40, 50)))
    return o


def hush(x, y, z, k, t):
    dark = rgb(18, 14, 28)
    o = [capsule(x, y, z, .28, 2.1 * k + .3, dark), sphere(x, y, z + 2.3 * k + .2, .24, dark)]

    def eyes(img, v):
        if k < .6: return
        c = v.p(x, y, z + 2.3 * k + .22)
        for sd in (-1, 1):
            cv2.circle(img, (int(c[0] + sd * 5), int(c[1])), 2, (255, 255, 255), -1, LA)
            v.glow.append((c[0] + sd * 5, c[1], 4, (255, 255, 255), 0.6))
    o.append(prim(2, x + .02, y + .02, z + 2.2, eyes))
    return o


def tree(x, y, z=1.0, s=1.0):
    leaf = rgb(70, 150, 70)
    return [shadow(x, y, z + .01, .9 * s), cyl(x, y, z, .16 * s, 1.3 * s, rgb(110, 80, 52)),
            sphere(x - .35 * s, y + .2 * s, z + 1.5 * s, .55 * s, shade(leaf, .9)),
            sphere(x + .3 * s, y - .25 * s, z + 1.6 * s, .6 * s, leaf),
            sphere(x, y, z + 2.1 * s, .55 * s, shade(leaf, 1.1))]


def tower(x, y, r, h, rings, t, base=rgb(44, 44, 76)):
    o = [cyl(x, y, 1, r, h, base)]
    for i, (zz, col) in enumerate(rings):
        def ring(img, v, zz=zz, col=col):
            c = v.p(x, y, 1 + zz)
            A = v.R(r) * 1.01
            cv2.ellipse(img, (int(c[0]), int(c[1])), (int(A), int(A * .5)), 0, 0, 180, col, 3, LA)
            v.glow.append((c[0], c[1] + A * .4, A * .6, col, 0.5))
        o.append(prim(2, x + .001 * i, y, 1 + zz, ring))
    return o


def pedestal(x, y, col):
    return [shadow(x, y, 1.01, .45), cyl(x, y, 1, .38, .9, rgb(70, 74, 96), top=col)]


def pad(x, y, t):
    k = 0.75 + 0.25 * math.sin(t * 3)
    return [disc(x, y, 1.01, .75, rgb(30, 80, 45), clamp(shade(rgb(90, 255, 130), k)), 0.6)]


def torch(x, y, z, t):
    f = 1 + 0.15 * math.sin(t * 13 + x)
    return [cyl(x, y, z, .06, .5, rgb(90, 60, 40)), ellipsoid(x, y, z + .62, .1, .16 * f, rgb(255, 160, 50), 1.0)]


def candle(x, y, t):
    f = 1 + 0.15 * math.sin(t * 11 + x)
    return [cyl(x, y, 1, .1, .35, rgb(240, 235, 215)), ellipsoid(x, y, 1.42, .05, .08 * f, rgb(255, 190, 70), 0.9)]


def crate(x, y, s=1.0):
    return [shadow(x + .45 * s, y + .45 * s, 1.01, .6 * s), rbox(x, y, 1, .9 * s, .9 * s, .8 * s, rgb(176, 132, 80))]


def barrel(x, y):
    return [shadow(x, y, 1.01, .45), cyl(x, y, 1, .36, .9, rgb(55, 95, 175))]
