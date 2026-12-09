"""Smooth cartoon renderer for Haul of Worlds. No voxels: rounded shapes, soft shading, glow.
Everything is drawn with OpenCV in a 3/4 overhead view."""
import math
import cv2
import numpy as np
from engine import W, H, rgb, shade, lerp

LA = cv2.LINE_AA
GS = 2  # glow layer downscale


def clamp(c):
    return tuple(int(max(0, min(255, v))) for v in c)


def mix(c1, c2, u):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * u) for i in range(3))


class View:
    def __init__(self, yaw, S, tgt):
        c, s = math.cos(yaw), math.sin(yaw)
        self.a, self.b, self.S, self.t = c - s, c + s, S, tgt
        self.vis_px, self.vis_py = (c + s) > 0, (c - s) > 0
        self.glow = []

    def p(self, x, y, z):
        dx, dy = x - self.t[0], y - self.t[1]
        return (W / 2 + (dx * self.a - dy * self.b) * self.S,
                H * 0.55 + (dx * self.b + dy * self.a) * self.S * 0.5 - (z - self.t[2]) * self.S)

    def ip(self, x, y, z):
        q = self.p(x, y, z)
        return (int(q[0]), int(q[1]))

    def depth(self, x, y, z=0.0):
        dx, dy = x - self.t[0], y - self.t[1]
        return dx * self.b + dy * self.a + 0.002 * z

    def R(self, r):
        return r * self.S * 1.05

    def add_glow(self, x, y, z, r, col, k=1.0):
        q = self.p(x, y, z)
        self.glow.append((q[0], q[1], self.R(r), col, k))


# primitive = (layer, x, y, z, draw(img, view)); layer 0 floor, 1 decal, 2 object
def prim(layer, x, y, z, fn):
    return (layer, x, y, z, fn)


def render(img, v, prims):
    for layer in (0, 1):
        for p in prims:
            if p[0] == layer: p[4](img, v)
    objs = [p for p in prims if p[0] == 2]
    objs.sort(key=lambda p: v.depth(p[1], p[2], p[3]))
    for p in objs: p[4](img, v)
    if v.glow:
        g = np.zeros((H // GS, W // GS, 3), np.float32)
        for (sx, sy, R, col, k) in v.glow:
            cv2.circle(g, (int(sx / GS), int(sy / GS)), max(1, int(R / GS)), tuple(float(c) * k for c in col), -1, LA)
        g = cv2.GaussianBlur(g, (0, 0), 6)
        g = cv2.resize(g, (W, H))
        img[:] = np.clip(img.astype(np.float32) + g * 0.9, 0, 255).astype(np.uint8)


def ipts(pts):
    return np.array([[int(p[0]), int(p[1])] for p in pts], np.int32)


# ------------------------------------------------------------------ basic shapes
def slab(x0, y0, x1, y1, z, top, side, pattern=None, depth=0.7):
    def fn(img, v):
        P = lambda x, y, zz: v.p(x, y, zz)
        if v.vis_px:
            cv2.fillPoly(img, [ipts([P(x1, y0, z), P(x1, y1, z), P(x1, y1, z - depth), P(x1, y0, z - depth)])], shade(side, .8), LA)
        if v.vis_py:
            cv2.fillPoly(img, [ipts([P(x0, y1, z), P(x1, y1, z), P(x1, y1, z - depth), P(x0, y1, z - depth)])], shade(side, .62), LA)
        cv2.fillPoly(img, [ipts([P(x0, y0, z), P(x1, y0, z), P(x1, y1, z), P(x0, y1, z)])], top, LA)
        if pattern: pattern(img, v)
        cv2.polylines(img, [ipts([P(x0, y1, z), P(x1, y1, z), P(x1, y0, z)])], False, shade(top, 1.15), 2, LA)
    return prim(0, 0, 0, z, fn)


def panel(x0, y0, x1, y1, z0, z1, col, k=0.82, deco=None, layer=0):
    def fn(img, v):
        pts = [v.p(x0, y0, z0), v.p(x1, y1, z0), v.p(x1, y1, z1), v.p(x0, y0, z1)]
        cv2.fillPoly(img, [ipts(pts)], shade(col, k), LA)
        if deco: deco(img, v)
        cv2.line(img, v.ip(x0, y0, z1), v.ip(x1, y1, z1), shade(col, k * 1.25), 3, LA)
    return prim(layer, (x0 + x1) / 2, (y0 + y1) / 2, z0, fn)


def rbox(x, y, z, w, d, h, col, glow=0.0, rr=None, out=True):
    """Rounded box: puffy edges, soft top highlight, dark outline."""
    def fn(img, v):
        P = lambda i, j, k: v.p(x + i * w, y + j * d, z + k * h)
        r = rr if rr is not None else max(1, int(min(w, d, h) * v.S * 0.12))
        allp = [P(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        hull = cv2.convexHull(ipts(allp))
        if out:
            cv2.polylines(img, [hull], True, shade(col, .35), 2 * r + 3, LA)
            cv2.fillPoly(img, [hull], shade(col, .35), LA)
        faces = []
        if v.vis_px: faces.append(([P(1, 0, 0), P(1, 1, 0), P(1, 1, 1), P(1, 0, 1)], .78))
        else: faces.append(([P(0, 0, 0), P(0, 1, 0), P(0, 1, 1), P(0, 0, 1)], .78))
        if v.vis_py: faces.append(([P(0, 1, 0), P(1, 1, 0), P(1, 1, 1), P(0, 1, 1)], .62))
        else: faces.append(([P(0, 0, 0), P(1, 0, 0), P(1, 0, 1), P(0, 0, 1)], .62))
        faces.append(([P(0, 0, 1), P(1, 0, 1), P(1, 1, 1), P(0, 1, 1)], 1.04))
        for pts, k in faces:
            c = shade(col, k)
            q = ipts(pts)
            cv2.polylines(img, [q], True, c, 2 * r, LA)
            cv2.fillPoly(img, [q], c, LA)
        a, b = P(0, 0, 1), P(1, 0, 1)
        cv2.line(img, (int(a[0] + r), int(a[1] + 1)), (int(b[0] - r), int(b[1] + 1)), shade(col, 1.3), max(1, r // 2), LA)
        if glow:
            c = P(.5, .5, .5)
            v.glow.append((c[0], c[1], v.R(max(w, d, h) * .7), col, glow))
    return prim(2, x + w / 2, y + d / 2, z, fn)


def sphere(x, y, z, r, col, glow=0.0, out=True, layer=2):
    def fn(img, v):
        cx, cy = v.p(x, y, z)
        R = v.R(r)
        if R < 0.8: return
        c = (int(cx), int(cy))
        if out: cv2.circle(img, c, int(R + 1.5), shade(col, .3), -1, LA)
        cv2.circle(img, c, int(R), shade(col, .68), -1, LA)
        cv2.circle(img, (int(cx - .12 * R), int(cy - .14 * R)), int(R * .84), col, -1, LA)
        cv2.circle(img, (int(cx - .36 * R), int(cy - .4 * R)), max(1, int(R * .2)), clamp(shade(col, 1.45)), -1, LA)
        if glow: v.glow.append((cx, cy, R * 1.6, col, glow))
    return prim(layer, x, y, z - r, fn)


def ellipsoid(x, y, z, rx, rz, col, glow=0.0):
    def fn(img, v):
        cx, cy = v.p(x, y, z)
        A, B = v.R(rx), rz * v.S
        c = (int(cx), int(cy))
        cv2.ellipse(img, c, (int(A + 1.5), int(B + 1.5)), 0, 0, 360, shade(col, .3), -1, LA)
        cv2.ellipse(img, c, (int(A), int(B)), 0, 0, 360, shade(col, .68), -1, LA)
        cv2.ellipse(img, (int(cx - .12 * A), int(cy - .14 * B)), (int(A * .84), int(B * .84)), 0, 0, 360, col, -1, LA)
        cv2.ellipse(img, (int(cx - .36 * A), int(cy - .42 * B)), (max(1, int(A * .22)), max(1, int(B * .16))), 0, 0, 360, clamp(shade(col, 1.45)), -1, LA)
        if glow: v.glow.append((cx, cy, max(A, B) * 1.5, col, glow))
    return prim(2, x, y, z - rz, fn)


def capsule(x, y, z, r, h, col, glow=0.0):
    def fn(img, v):
        bx, by = v.p(x, y, z + r)
        tx, ty = v.p(x, y, z + max(r, h - r))
        R = v.R(r)
        def shape(off_x, off_y, rad, c):
            cv2.circle(img, (int(bx + off_x), int(by + off_y)), int(rad), c, -1, LA)
            cv2.circle(img, (int(tx + off_x), int(ty + off_y)), int(rad), c, -1, LA)
            cv2.rectangle(img, (int(bx + off_x - rad), int(ty + off_y)), (int(bx + off_x + rad), int(by + off_y)), c, -1)
        shape(0, 0, R + 1.5, shade(col, .3))
        shape(0, 0, R, shade(col, .68))
        shape(-.14 * R, -.08 * R, R * .8, col)
        cv2.ellipse(img, (int(tx - .38 * R), int(ty - .2 * R)), (max(1, int(R * .18)), max(1, int(R * .35 + (by - ty) * .2))), 0, 0, 360,
                    clamp(shade(col, 1.4)), -1, LA)
        if glow: v.glow.append(((bx + tx) / 2, (by + ty) / 2, R * 2, col, glow))
    return prim(2, x, y, z, fn)


def cyl(x, y, z, r, h, col, glow=0.0, top=None, out=True):
    def fn(img, v):
        bx, by = v.p(x, y, z)
        tx, ty = v.p(x, y, z + h)
        A = v.R(r)
        B = A * 0.5
        def body(off, wmul, c):
            cv2.ellipse(img, (int(bx + off), int(by)), (int(A * wmul), int(B)), 0, 0, 180, c, -1, LA)
            cv2.rectangle(img, (int(bx + off - A * wmul), int(ty)), (int(bx + off + A * wmul), int(by)), c, -1)
        if out:
            cv2.ellipse(img, (int(bx), int(by)), (int(A + 1.5), int(B + 1.5)), 0, 0, 180, shade(col, .3), -1, LA)
            cv2.rectangle(img, (int(bx - A - 1.5), int(ty)), (int(bx + A + 1.5), int(by)), shade(col, .3), -1)
            cv2.ellipse(img, (int(tx), int(ty)), (int(A + 1.5), int(B + 1.5)), 0, 0, 360, shade(col, .3), -1, LA)
        body(0, 1.0, shade(col, .66))
        body(-A * .18, .7, shade(col, .9))
        body(-A * .45, .18, clamp(shade(col, 1.15)))
        cv2.ellipse(img, (int(tx), int(ty)), (int(A), int(B)), 0, 0, 360, top or clamp(shade(col, 1.12)), -1, LA)
        if glow: v.glow.append(((bx + tx) / 2, (by + ty) / 2, max(A, (by - ty) / 2) * 1.4, col, glow))
    return prim(2, x, y, z, fn)


def shadow(x, y, z, r, k=0.35):
    def fn(img, v):
        cx, cy = v.p(x, y, z)
        A, B = int(v.R(r)), int(v.R(r) * .5)
        x0, y0, x1, y1 = max(0, int(cx) - A - 2), max(0, int(cy) - B - 2), min(W, int(cx) + A + 3), min(H, int(cy) + B + 3)
        if x1 <= x0 or y1 <= y0: return
        roi = img[y0:y1, x0:x1]
        m = np.zeros(roi.shape[:2], np.float32)
        cv2.ellipse(m, (int(cx) - x0, int(cy) - y0), (A, B), 0, 0, 360, 1.0, -1, LA)
        m = cv2.GaussianBlur(m, (0, 0), 2)
        roi[:] = (roi * (1 - k * m[:, :, None])).astype(np.uint8)
    return prim(1, x, y, z, fn)


def disc(x, y, z, r, col, ring=None, glow=0.0, layer=1):
    def fn(img, v):
        cx, cy = v.p(x, y, z)
        A, B = int(v.R(r)), int(v.R(r) * .5)
        cv2.ellipse(img, (int(cx), int(cy)), (A, B), 0, 0, 360, col, -1, LA)
        if ring: cv2.ellipse(img, (int(cx), int(cy)), (A, B), 0, 0, 360, ring, 3, LA)
        if glow: v.glow.append((cx, cy, A, ring or col, glow))
    return prim(layer, x, y, z, fn)


def line3(p0, p1, col, th=2, glow=0.0, layer=2):
    def fn(img, v):
        a, b = v.ip(*p0), v.ip(*p1)
        cv2.line(img, a, b, col, th, LA)
        if glow:
            for u in (0.15, 0.5, 0.85):
                v.glow.append((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, th * 3, col, glow))
    return prim(layer, (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, min(p0[2], p1[2]), fn)


def poly3(pts, col, layer=2, edge=None):
    def fn(img, v):
        q = ipts([v.p(*p) for p in pts])
        cv2.fillPoly(img, [q], col, LA)
        if edge: cv2.polylines(img, [q], True, edge, 1, LA)
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return prim(layer, cx, cy, min(p[2] for p in pts), fn)


def spark(x, y, z, r, col, glow=0.6):
    def fn(img, v):
        cx, cy = v.p(x, y, z)
        R = max(1, int(v.R(r)))
        cv2.circle(img, (int(cx), int(cy)), R, col, -1, LA)
        if glow: v.glow.append((cx, cy, R * 2, col, glow))
    return prim(2, x, y, z, fn)


def portal(cx, cy, cz, col, sc, tt):
    """Flat swirling floor portal."""
    def fn(img, v):
        c = v.p(cx, cy, cz)
        A = v.R(0.95 * sc)
        B = A * 0.5
        if A < 2: return
        cc = (int(c[0]), int(c[1]))
        cv2.ellipse(img, cc, (int(A * 1.2), int(B * 1.2)), 0, 0, 360, shade(col, .4), -1, LA)
        cv2.ellipse(img, cc, (int(A), int(B)), 0, 0, 360, col, -1, LA)
        cv2.ellipse(img, cc, (int(A * .72), int(B * .72)), 0, 0, 360, shade(col, .25), -1, LA)
        for j in range(4):
            a0 = (tt * (140 + 40 * j) + j * 90) % 360
            cv2.ellipse(img, cc, (int(A * (.85 - .14 * j)), int(B * (.85 - .14 * j))), 0, a0, a0 + 120, clamp(shade(col, 1.6)), 2, LA)
        v.glow.append((c[0], c[1], A * 1.3, col, 0.9))
    return prim(1, cx, cy, cz, fn)


def text3(x, y, z, txt, col, sc=0.5):
    def fn(img, v):
        q = v.ip(x, y, z)
        cv2.putText(img, txt, q, cv2.FONT_HERSHEY_DUPLEX, sc, col, 1, LA)
    return prim(2, x, y, z, fn)
