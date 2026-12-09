"""Tiny isometric voxel renderer (numpy + OpenCV). No game engine, pure drawing."""
import math
import cv2
import numpy as np

W, H, FPS = 854, 480, 24


def rgb(r, g, b):
    return (b, g, r)


def shade(c, k):
    return (int(max(0, min(255, c[0] * k))), int(max(0, min(255, c[1] * k))), int(max(0, min(255, c[2] * k))))


def lerp(a, b, u):
    u = max(0.0, min(1.0, u))
    return a + (b - a) * u


def lerp3(c1, c2, u):
    return tuple(lerp(c1[i], c2[i], u) for i in range(3))


def hsh(x, y, z):
    n = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791)
    return ((n & 0xFFFF) / 65535.0)


class World:
    """Unit blocks. color = (top, side) BGR tuples, flag 0 normal, 1 lava, 2 glow."""

    def __init__(self):
        self.b = {}
        self.cache = None

    def set(self, p, top, side=None, flag=0):
        self.b[p] = (top, side or top, flag)
        self.cache = None

    def rm(self, p):
        if p in self.b:
            del self.b[p]
            self.cache = None

    def fill(self, x0, x1, y0, y1, z0, z1, top, side=None, flag=0):
        for x in range(x0, x1):
            for y in range(y0, y1):
                for z in range(z0, z1):
                    self.b[(x, y, z)] = (top, side or top, flag)
        self.cache = None

    def arrays(self):
        if self.cache is None:
            rows = []
            b = self.b
            for (x, y, z), (ct, cs, fl) in b.items():
                m = 0
                if (x, y, z + 1) not in b: m |= 1
                if (x + 1, y, z) not in b: m |= 2
                if (x - 1, y, z) not in b: m |= 4
                if (x, y + 1, z) not in b: m |= 8
                if (x, y - 1, z) not in b: m |= 16
                if m:
                    rows.append((x, y, z, m, fl, ct, cs))
            n = len(rows)
            P = np.zeros((n, 3), np.float32)
            M = np.zeros(n, np.int32)
            F = np.zeros(n, np.int32)
            V = np.zeros(n, np.float32)
            CT, CS = [], []
            for i, (x, y, z, m, fl, ct, cs) in enumerate(rows):
                P[i] = (x, y, z)
                M[i] = m
                F[i] = fl
                V[i] = 0.93 + 0.1 * hsh(x, y, z)
                CT.append(ct)
                CS.append(cs)
            self.cache = (P, M, F, V, CT, CS)
        return self.cache


class Cam:
    def __init__(self):
        self.yaw = 0.0
        self.S = 28.0
        self.t = [8.0, 8.0, 1.0]


def box(x, y, z, w, d, h, color, flag=0):
    return ("box", x, y, z, w, d, h, color, flag)


def portal(cx, cy, cz, orient, color, scale, t):
    return ("portal", cx, cy, cz, orient, color, scale, t)


def spark(x, y, z, size, color):
    return ("spark", x, y, z, size, color)


def render_world(img, world, extras, cam, t):
    c, s = math.cos(cam.yaw), math.sin(cam.yaw)
    a, b = c - s, c + s
    S = cam.S
    tx, ty, tz = cam.t
    P, M, F, V, CT, CS = world.arrays()
    vis_px, vis_nx = (c + s) > 0, (c + s) < 0
    vis_py, vis_ny = (c - s) > 0, (c - s) < 0
    k = 0.2 / 1.414
    sh_px, sh_nx = 0.72 + k * (c - s), 0.72 - k * (c - s)
    sh_py, sh_ny = 0.72 - k * (s + c), 0.72 + k * (s + c)
    ox0, oy0 = W / 2, H * 0.55

    def origin(x, y, z):
        dx, dy = x - tx, y - ty
        return ox0 + (dx * a - dy * b) * S, oy0 + (dx * b + dy * a) * S * 0.5 - (z - tz) * S, dx * b + dy * a + 0.001 * z

    # blocks vectorised
    if len(P):
        dx = P[:, 0] - tx
        dy = P[:, 1] - ty
        ox = ox0 + (dx * a - dy * b) * S
        oy = oy0 + (dx * b + dy * a) * S * 0.5 - (P[:, 2] - tz) * S
        key = dx * b + dy * a + 0.001 * P[:, 2] + 0.5 * (a + b)
        ok = (ox > -S * 2) & (ox < W + S * 2) & (oy > -S * 3) & (oy < H + S * 3)
        idx = np.nonzero(ok)[0]
        idx = idx[np.argsort(key[idx])]
    else:
        idx = np.zeros(0, np.int64)
        ox = oy = key = None

    ex = []
    for e in extras:
        if e[0] == "box":
            o = origin(e[1], e[2], e[3])
            ex.append((o[2] + 0.5 * (e[4] * b + e[5] * a), e))
        elif e[0] == "portal":
            o = origin(e[1], e[2], e[3])
            ex.append((o[2] + 0.35, e))
        else:
            o = origin(e[1], e[2], e[3])
            ex.append((o[2] + 0.2, e))
    ex.sort(key=lambda r: r[0])
    ei = 0

    Sa, Sb = a * S, b * S

    def corners(ox_, oy_, w, d, h):
        def cp(i, j, kk):
            return (int(ox_ + i * Sa - j * Sb), int(oy_ + (i * Sb + j * Sa) * 0.5 - kk * S))
        return cp

    def draw_faces(ox_, oy_, w, d, h, mask, ct, cs, var):
        cp = corners(ox_, oy_, w, d, h)
        if mask & 1:
            pts = np.array([cp(0, 0, h), cp(w, 0, h), cp(w, d, h), cp(0, d, h)], np.int32)
            cv2.fillConvexPoly(img, pts, shade(ct, var))
        if (mask & 2) and vis_px:
            pts = np.array([cp(w, 0, 0), cp(w, d, 0), cp(w, d, h), cp(w, 0, h)], np.int32)
            cv2.fillConvexPoly(img, pts, shade(cs, sh_px * var))
        if (mask & 4) and vis_nx:
            pts = np.array([cp(0, 0, 0), cp(0, d, 0), cp(0, d, h), cp(0, 0, h)], np.int32)
            cv2.fillConvexPoly(img, pts, shade(cs, sh_nx * var))
        if (mask & 8) and vis_py:
            pts = np.array([cp(0, d, 0), cp(w, d, 0), cp(w, d, h), cp(0, d, h)], np.int32)
            cv2.fillConvexPoly(img, pts, shade(cs, sh_py * var))
        if (mask & 16) and vis_ny:
            pts = np.array([cp(0, 0, 0), cp(w, 0, 0), cp(w, 0, h), cp(0, 0, h)], np.int32)
            cv2.fillConvexPoly(img, pts, shade(cs, sh_ny * var))

    def draw_extra(e):
        kind = e[0]
        if kind == "box":
            _, x, y, z, w, d, h, col, fl = e
            o = origin(x, y, z)
            var = 1.0 + (0.15 * math.sin(t * 6) if fl else 0)
            draw_faces(o[0], o[1], w, d, h, 31, col, col, var)
        elif kind == "spark":
            _, x, y, z, size, col = e
            o = origin(x, y, z)
            r = max(1, int(size * S))
            cv2.rectangle(img, (int(o[0]) - r, int(o[1]) - r), (int(o[0]) + r, int(o[1]) + r), col, -1)
        else:
            draw_portal(e)

    def draw_portal(e):
        _, cx, cy, cz, orient, col, sc, tt = e
        sign = 1 if orient[0] == "+" else -1
        ax = orient[1]
        if ax == "x":
            if (sign > 0 and not vis_px) or (sign < 0 and not vis_nx): return
        elif ax == "y":
            if (sign > 0 and not vis_py) or (sign < 0 and not vis_ny): return
        else:
            if sign < 0: return
        ra, rb = (0.5, 0.95) if ax != "z" else (0.62, 0.95)
        N = 28

        def ring(scale, phase=0.0):
            pts = []
            for i in range(N):
                th = i / N * 2 * math.pi + phase
                u, v = math.cos(th) * ra * scale * sc, math.sin(th) * rb * scale * sc
                if ax == "x":
                    p = (cx, cy + u, cz + v)
                elif ax == "y":
                    p = (cx + u, cy, cz + v)
                else:
                    p = (cx + u, cy + v, cz)
                o = origin(*p)
                pts.append((int(o[0]), int(o[1])))
            return np.array(pts, np.int32)

        cv2.fillConvexPoly(img, ring(1.25), shade(col, 0.45), cv2.LINE_AA)
        cv2.fillConvexPoly(img, ring(1.0), col, cv2.LINE_AA)
        cv2.fillConvexPoly(img, ring(0.78), shade(col, 1.25 + 0.15 * math.sin(tt * 5)), cv2.LINE_AA)
        cv2.fillConvexPoly(img, ring(0.58), shade(col, 0.28), cv2.LINE_AA)
        for j in range(3):
            r = ring(0.86 - 0.12 * j, tt * (2.5 + j))
            cv2.polylines(img, [r[: N // 3 + 2]], False, shade(col, 1.5), 1, cv2.LINE_AA)

    for i in idx:
        kk = key[i]
        while ei < len(ex) and ex[ei][0] <= kk:
            draw_extra(ex[ei][1]); ei += 1
        fl = F[i]
        ct, cs = CT[i], CS[i]
        if fl == 1:
            u = 0.85 + 0.25 * math.sin(t * 2.2 + P[i, 0] * 0.9 + P[i, 1] * 0.7)
            ct = cs = shade(ct, u)
        elif fl == 2:
            u = 0.9 + 0.15 * math.sin(t * 3 + P[i, 2])
            ct = cs = shade(ct, u)
        draw_faces(ox[i], oy[i], 1, 1, 1, int(M[i]), ct, cs, float(V[i]))
    while ei < len(ex):
        draw_extra(ex[ei][1]); ei += 1


def sky_gradient(top, bot):
    t = np.array(top, np.float32)
    bt = np.array(bot, np.float32)
    u = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    g = (t[None, :] * (1 - u) + bt[None, :] * u).astype(np.uint8)
    return np.repeat(g[:, None, :], W, axis=1)


_vig = None


def vignette(img, strength=0.55):
    global _vig
    if _vig is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        _vig = np.clip(1 - strength * np.clip(r - 0.55, 0, 1) ** 1.5, 0, 1)
        _vig = np.repeat(_vig[:, :, None], 3, axis=2).astype(np.float32)
    return (img.astype(np.float32) * _vig).astype(np.uint8)


def humanoid(x, y, z, hx, hy, phase, moving, arms_up=0.0, col=None):
    col = col or {}
    shirt = col.get("shirt", rgb(40, 170, 205))
    pants = col.get("pants", rgb(70, 70, 150))
    skin = col.get("skin", rgb(205, 155, 115))
    hair = col.get("hair", rgb(90, 60, 40))
    n = math.hypot(hx, hy) or 1.0
    hx, hy = hx / n, hy / n
    sw = math.sin(phase) * 0.22 if moving else 0.0
    out = []
    out.append(box(x - 0.24 + hx * sw, y - 0.11 + hy * sw, z, 0.22, 0.22, 0.6, pants))
    out.append(box(x + 0.02 - hx * sw, y - 0.11 - hy * sw, z, 0.22, 0.22, 0.6, pants))
    out.append(box(x - 0.25, y - 0.14, z + 0.6, 0.5, 0.28, 0.62, shirt))
    out.append(box(x - 0.43 - hx * sw * 0.8, y - 0.09 - hy * sw * 0.8, z + 0.6 + arms_up * 0.35, 0.18, 0.18, 0.6, skin))
    out.append(box(x + 0.25 + hx * sw * 0.8, y - 0.09 + hy * sw * 0.8, z + 0.6 + arms_up * 0.35, 0.18, 0.18, 0.6, skin))
    out.append(box(x - 0.22, y - 0.22, z + 1.22, 0.44, 0.44, 0.44, skin))
    out.append(box(x - 0.24, y - 0.24, z + 1.52, 0.48, 0.48, 0.18, hair))
    return out


def lens_sprite(img, cx, cy, r, t, talking, look=(0.0, 0.0)):
    """MORTAR: a hovering facility-AI lens. Original design."""
    cv2.circle(img, (cx, cy), int(r * 1.35), (38, 34, 34), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(r * 1.35), (90, 90, 96), 2, cv2.LINE_AA)
    glow = 0.7 + 0.3 * math.sin(t * 6) if talking else 0.55
    cv2.circle(img, (cx, cy), r, shade(rgb(255, 170, 40), glow), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(r * 0.72), shade(rgb(255, 215, 120), glow), -1, cv2.LINE_AA)
    px, py = int(cx + look[0] * r * 0.25), int(cy + look[1] * r * 0.25)
    cv2.circle(img, (px, py), max(2, int(r * (0.3 + (0.08 * math.sin(t * 9) if talking else 0)))), (15, 12, 12), -1, cv2.LINE_AA)
    cv2.circle(img, (px - int(r * 0.1), py - int(r * 0.1)), max(1, int(r * 0.08)), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - int(r * 1.35)), (cx, cy - int(r * 2.4)), (90, 90, 96), 3, cv2.LINE_AA)


_mark = None


def mark(img):
    """Bottom-left credit: 'A STOVEPIPE CREATION' in Anton with shadow and an orange rule."""
    global _mark
    if _mark is None:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype("/usr/share/fonts/truetype/google-fonts/ofl/anton/Anton-Regular.ttf", 22)
        small = ImageFont.truetype("/usr/share/fonts/truetype/google-fonts/ofl/anton/Anton-Regular.ttf", 12)
        im = Image.new("RGBA", (260, 52), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        def spaced(x, y, text, f, fill, sp):
            for ch in text:
                d.text((x, y), ch, font=f, fill=fill)
                x += d.textlength(ch, font=f) + sp
            return x
        spaced(3, 15, "A", small, (0, 0, 0, 170), 4)
        spaced(2, 14, "A", small, (255, 150, 30, 255), 4)
        spaced(21, 3, "STOVEPIPE", font, (0, 0, 0, 170), 3)
        spaced(20, 2, "STOVEPIPE", font, (255, 255, 255, 255), 3)
        d.rectangle((2, 32, 138, 33), fill=(255, 150, 30, 255))
        spaced(3, 36, "CREATION", small, (0, 0, 0, 170), 8)
        spaced(2, 35, "CREATION", small, (255, 150, 30, 255), 8)
        _mark = np.array(im)
    h, w = _mark.shape[:2]
    y0, x0 = H - h - 8, 12
    a = _mark[:, :, 3:4].astype(np.float32) / 255.0
    roi = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
    img[y0:y0 + h, x0:x0 + w] = (roi * (1 - a) + _mark[:, :, 2::-1].astype(np.float32) * a).astype(np.uint8)


def wrap(text, width_chars=58):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width_chars:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur: lines.append(cur)
    return lines


SPEAKERS = {}


def subtitle(img, who, text, alpha=1.0):
    col = SPEAKERS.get(who, (255, 255, 255))
    lines = wrap(text)
    lh = 26
    h = lh * len(lines) + 34
    y0 = H - h - 56
    ov = img.copy()
    cv2.rectangle(ov, (60, y0), (W - 60, y0 + h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.55 * alpha, img, 1 - 0.55 * alpha, 0, img)
    cv2.putText(img, who, (76, y0 + 22), cv2.FONT_HERSHEY_DUPLEX, 0.55, col, 1, cv2.LINE_AA)
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (76, y0 + 28 + 26 * (i + 1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (245, 245, 245), 1, cv2.LINE_AA)


def center_text(img, text, y, scale=1.0, col=(255, 255, 255), thick=2, alpha=1.0):
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x = (W - tw) // 2
    if alpha < 1.0:
        ov = img.copy()
        cv2.putText(ov, text, (x, y), font, scale, col, thick, cv2.LINE_AA)
        cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)
    else:
        cv2.putText(img, text, (x, y), font, scale, col, thick, cv2.LINE_AA)
