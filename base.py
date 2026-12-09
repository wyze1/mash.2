"""Shared scene machinery for Haul of Worlds: actors, loot, quota HUD, darkness, dispatcher sprite."""
import math
import subprocess
import numpy as np
import cv2
import engine
from engine import *
import audio

DUR = 100
N = DUR * FPS
QUOTA = 50000

ORANGE_BOT, TEAL_BOT = rgb(235, 130, 40), rgb(40, 195, 185)
engine.SPEAKERS.update({
    "LUG": rgb(255, 175, 80), "PIP": rgb(100, 240, 225), "TALLY": rgb(150, 240, 120),
    "INKWELL": rgb(205, 160, 255), "MAREN": rgb(255, 140, 170), "DOT": rgb(250, 225, 120),
})
ROBOTS = {"LUG": (ORANGE_BOT, 1.0), "PIP": (TEAL_BOT, 0.78)}


def path_info(kf, t):
    i = 0
    for j, k in enumerate(kf):
        if k[0] <= t: i = j
        else: break
    k0 = kf[i]
    if i == len(kf) - 1:
        p, mv = tuple(k0[1:4]), False
        dx = dy = 0.0
    else:
        k1 = kf[i + 1]
        u = (t - k0[0]) / max(1e-6, (k1[0] - k0[0]))
        p = tuple(k0[m] + (k1[m] - k0[m]) * u for m in (1, 2, 3))
        dx, dy = k1[1] - k0[1], k1[2] - k0[2]
        mv = math.hypot(dx, dy) > 1e-6
    if not mv:
        dx = dy = 0.0
        for j in range(min(i, len(kf) - 2), -1, -1):
            ddx, ddy = kf[j + 1][1] - kf[j][1], kf[j + 1][2] - kf[j][2]
            if math.hypot(ddx, ddy) > 1e-6:
                dx, dy = ddx, ddy
                break
        if dx == dy == 0: dx = 1.0
    return p, (dx, dy), mv


from toon import View, render, shadow, portal as toon_portal, spark as toon_spark, clamp
import props


class Scene:
    sky_top, sky_bot = rgb(30, 30, 50), rgb(60, 60, 90)
    music = (60, "maj", 80, 0.3, False)
    chapter = None
    dark = None          # ambient level (0..1) when the scene is lit only by lamps
    bank_start = 0
    quota = QUOTA
    tally_on = True

    def __init__(self):
        self.static = []
        self.dialog, self.sfx, self.parts = [], [], []
        self.portals, self.shake, self.banks, self.hits = [], [], [], []
        self.items, self.decor, self.haul = [], [], []
        self.actors, self.hide, self.arms = {}, {}, {}
        self.cam = Cam()
        self.opi = 0
        self.tgt = None
        self.rng = np.random.default_rng(3)
        self.build()

    def puff(self, t, x, y, z, color, n=10, up=1.8):
        v = self.rng.uniform(-1, 1, (n, 3)) * np.array([1.4, 1.4, 1.0]) + np.array([0, 0, up])
        self.parts.append((t, x, y, z, color, v))

    def particles(self, t):
        out = []
        for (t0, x, y, z, col, v) in self.parts:
            dt = t - t0
            if 0 <= dt < 1.0:
                for k in range(len(v)):
                    out.append(toon_spark(x + v[k, 0] * dt, y + v[k, 1] * dt, z + v[k, 2] * dt - 4.5 * dt * dt, 0.06 * (1 - dt) + 0.01, col, 0.3))
        return out

    def portal_extras(self, t):
        out = []
        for (t0, t1, x, y, z, orient, col) in self.portals:
            if t0 <= t <= t1:
                sc = min(1, (t - t0) / 0.6) * min(1, (t1 - t) / 0.5)
                out.append(toon_portal(x, y, z, col, sc * 1.4, t))
        return out

    # ---- actors and loot
    def visible(self, name, t):
        return not any(a <= t < b for a, b in self.hide.get(name, ()))

    def pos(self, name, t):
        return path_info(self.actors[name], t)

    def holding(self, name, t):
        for it in self.items:
            for (a, b, who) in it["carry"]:
                if a <= t < b and (who == name or who == "BOTH"): return True
        return False

    def item_pos(self, it, t):
        for (a, b, who) in it["carry"]:
            if a <= t < b:
                if who == "BOTH":
                    (p1, _, _), (p2, _, _) = self.pos("LUG", t), self.pos("PIP", t)
                    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, max(p1[2], p2[2]) + 0.95)
                p, _, _ = self.pos(who, t)
                s = ROBOTS[who][1]
                return (p[0], p[1], p[2] + 1.22 * s + 0.05)
        p, _, _ = path_info(it["kf"], t)
        return p

    def add_item(self, kind, kf, carry=(), gone=None):
        self.items.append({"kind": kind, "kf": kf, "carry": list(carry), "gone": gone})

    def actor_extras(self, t):
        out = []
        for name in self.actors:
            if name not in ROBOTS or not self.visible(name, t): continue
            p, h, mv = self.pos(name, t)
            body, s = ROBOTS[name]
            arms = 1.0 if self.holding(name, t) else 0.0
            for a, b in self.arms.get(name, ()):
                if a <= t < b: arms = 1.0
            out += props.robot(p[0], p[1], p[2], h[0], h[1], t, mv, body, s, arms)
        for it in self.items:
            if it["gone"] is not None and t >= it["gone"]: continue
            x, y, z = self.item_pos(it, t)
            out += props.loot(it["kind"], x, y, z, t)
        return out

    def extras(self, t):
        return []

    def dynamic(self, t):
        return []

    # ---- camera, sky, light
    def camera(self, t):
        pts = [self.pos(n, t)[0] for n in self.actors if n in ROBOTS and self.visible(n, t)]
        if not pts: pts = [(10, 10, 1)]
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        return -0.2 + 0.12 * math.sin(t * 0.05), 38.0, (mx, my, 1.4)

    def sky(self, t):
        return sky_gradient(self.sky_top, self.sky_bot)

    def project(self, x, y, z):
        c, s = math.cos(self.cam.yaw), math.sin(self.cam.yaw)
        a, b = c - s, c + s
        S = self.cam.S
        tx, ty, tz = self.cam.t
        dx, dy = x - tx, y - ty
        return W / 2 + (dx * a - dy * b) * S, H * 0.55 + (dx * b + dy * a) * S * 0.5 - (z - tz) * S

    def lights(self, t):
        return []

    def lamp_list(self, t):
        out = []
        for name in self.actors:
            if name not in ROBOTS or not self.visible(name, t): continue
            p, _, _ = self.pos(name, t)
            sx, sy = self.project(p[0], p[1], p[2] + 0.6)
            out.append((sx, sy, 120 * ROBOTS[name][1], 1.0))
        for it in self.items:
            if it["gone"] is not None and t >= it["gone"]: continue
            if it["kind"] in ("vase", "heart", "core", "engine"):
                x, y, z = self.item_pos(it, t)
                sx, sy = self.project(x, y, z + 0.3)
                out.append((sx, sy, 70, 0.8))
        for (x, y, z, r, k) in self.lights(t):
            sx, sy = self.project(x, y, z)
            out.append((sx, sy, r, k))
        return out

    _grid = None

    def darken(self, img, t):
        if self.dark is None: return img
        if Scene._grid is None:
            yy, xx = np.mgrid[0:H:2, 0:W:2].astype(np.float32)
            Scene._grid = (xx, yy)
        xx, yy = Scene._grid
        m = np.zeros_like(xx)
        for (sx, sy, r, k) in self.lamp_list(t):
            if sx < -r * 2 or sx > W + r * 2 or sy < -r * 2 or sy > H + r * 2: continue
            m = np.maximum(m, k * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * r * r)))
        m = cv2.resize(self.dark + (1 - self.dark) * np.clip(m, 0, 1), (W, H))
        tint = np.array([1.12, 0.95, 0.9], np.float32)
        lit = m[:, :, None]
        out = img.astype(np.float32) * lit * (1 - (1 - lit) * (1 - tint))
        return np.clip(out, 0, 255).astype(np.uint8)

    def post(self, img, t):
        pass

    def overlay(self, img, t):
        pass

    # ---- HUD
    def banked(self, t):
        v = self.bank_start
        for (tb, amt) in self.banks:
            if t >= tb: v += amt * min(1, (t - tb) / 1.2)
        return int(round(v))

    def hud(self, img, t):
        q = self.quota_at(t)
        v = self.banked(t) if q == QUOTA else 0
        ov = img.copy()
        cv2.rectangle(ov, (12, 12), (232, 62), (20, 20, 24), -1)
        cv2.addWeighted(ov, 0.6, img, 0.4, 0, img)
        cv2.putText(img, "QUOTA", (22, 30), cv2.FONT_HERSHEY_DUPLEX, 0.42, rgb(150, 240, 120), 1, cv2.LINE_AA)
        cv2.putText(img, f"${v:,} / ${q:,}", (78, 30), cv2.FONT_HERSHEY_DUPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        fr = max(0.0, min(1.0, v / q))
        cv2.rectangle(img, (22, 40), (222, 52), (60, 60, 66), -1)
        col = rgb(150, 240, 120) if fr < 1 else rgb(255, 215, 80)
        cv2.rectangle(img, (22, 40), (22 + int(200 * fr), 52), col, -1)
        y = 84
        for (th, label, val) in self.haul_now(t):
            cv2.putText(img, f"{label} ${val:,}", (22, y), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            y += 22
        for (tb, amt) in self.banks:
            if 0 <= t - tb < 2.0:
                a = 1 - (t - tb) / 2.0
                yy = int(y + 4 - 14 * (t - tb))
                ov = img.copy()
                cv2.putText(ov, f"+${amt:,}", (22, yy), cv2.FONT_HERSHEY_DUPLEX, 0.7, rgb(120, 255, 130), 2, cv2.LINE_AA)
                cv2.addWeighted(ov, a, img, 1 - a, 0, img)
        for (th, amt) in self.hits:
            if 0 <= t - th < 2.0:
                a = 1 - (t - th) / 2.0
                yy = int(y + 4 + 10 * (t - th))
                ov = img.copy()
                cv2.putText(ov, f"-${amt:,}", (120, yy), cv2.FONT_HERSHEY_DUPLEX, 0.7, rgb(255, 70, 60), 2, cv2.LINE_AA)
                cv2.addWeighted(ov, a, img, 1 - a, 0, img)
                if t - th < 0.25:
                    cv2.rectangle(img, (0, 0), (W - 1, H - 1), rgb(255, 50, 40), 6)

    def quota_at(self, t):
        return QUOTA

    def haul_now(self, t):
        out = []
        for (t0, t1, label, start, drops) in self.haul:
            if t0 <= t < t1:
                v = start - sum(a for (th, a) in drops if t >= th)
                out.append((t0, label, v))
        return out

    def tally(self, img, t, talking):
        """TALLY, the dispatcher: a little ledger terminal. Original design."""
        x0, y0, w, h = W - 96, 14, 80, 60
        cv2.rectangle(img, (x0 - 4, y0 - 4), (x0 + w + 4, y0 + h + 4), (50, 52, 58), -1)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (20, 40, 22), -1)
        g = rgb(150, 240, 120)
        for yy in range(y0 + 2, y0 + h, 4):
            cv2.line(img, (x0, yy), (x0 + w, yy), (26, 52, 28), 1)
        cv2.putText(img, "$", (x0 + 30, y0 + 34), cv2.FONT_HERSHEY_DUPLEX, 0.9, g, 2, cv2.LINE_AA)
        if talking:
            pts = [(x0 + 10 + i * 6, int(y0 + 48 + 5 * math.sin(t * 30 + i * 1.7))) for i in range(11)]
        else:
            pts = [(x0 + 10 + i * 6, y0 + 48) for i in range(11)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, g, 1, cv2.LINE_AA)
        cv2.putText(img, "TALLY", (x0 + 18, y0 + h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, g, 1, cv2.LINE_AA)

    def speaking(self, t):
        for (a, b, who, txt) in self.dialog:
            if a <= t < b: return who, txt, min(1, (t - a) / 0.25, (b - t) / 0.25)
        return None

    def ink_glow(self, img, k):
        ov = img.copy()
        for i in range(6):
            cv2.rectangle(ov, (i * 3, i * 3), (W - 1 - i * 3, H - 1 - i * 3), rgb(170, 90, 255), 3)
        cv2.addWeighted(ov, 0.5 * k, img, 1 - 0.5 * k, 0, img)

    def chapter_card(self, img, t):
        if self.chapter and 0.5 < t < 5.0:
            a = min(1, (t - 0.5) / 0.6, (5.0 - t) / 0.6)
            center_text(img, self.chapter[0], 120, 0.55, rgb(205, 160, 255), 1, a)
            center_text(img, self.chapter[1], 160, 1.2, (255, 255, 255), 2, a)

    # ---- one frame and the render loop
    def frame(self, t):
        yaw, S, tg = self.camera(t)
        if self.tgt is None: self.tgt = list(tg)
        for i in range(3): self.tgt[i] += (tg[i] - self.tgt[i]) * 0.07
        self.cam.yaw, self.cam.S, self.cam.t = yaw, S, self.tgt
        img = self.sky(t).copy()
        self.view = View(yaw, S, self.tgt)
        prims = self.static + self.dynamic(t) + self.actor_extras(t) + self.extras(t) + self.portal_extras(t) + self.particles(t)
        render(img, self.view, prims)
        img = self.darken(img, t)
        self.post(img, t)
        img = vignette(img, 0.5)
        for a, b in self.shake:
            if a <= t < b:
                img = np.roll(img, (int(4 * math.sin(t * 53)), int(5 * math.sin(t * 41))), (0, 1))
        self.overlay(img, t)
        self.chapter_card(img, t)
        sp = self.speaking(t)
        if sp and sp[0] == "INKWELL": self.ink_glow(img, sp[2])
        self.hud(img, t)
        if self.tally_on: self.tally(img, t, bool(sp and sp[0] == "TALLY"))
        if sp: subtitle(img, sp[0], sp[1], sp[2])
        self.final(img, t)
        mark(img)
        k = min(1.0, t / 0.6, (DUR - t) / 0.6)
        if k < 1: img = (img.astype(np.float32) * max(0, k)).astype(np.uint8)
        return img

    def final(self, img, t):
        pass

    def run(self, idx, outdir):
        wav = f"{outdir}/s{idx}.wav"
        r, mode, bpm, inten, sp = self.music
        ev = list(self.sfx)
        for (tb, _) in self.banks: ev.append((tb, "bank"))
        for (th, _) in self.hits: ev.append((th, "crack"))
        ev += [(d[0], "radio") for d in self.dialog if d[2] == "TALLY"]
        for pt in self.portals: ev.append((pt[0], "rift"))
        audio.build(wav, DUR, r, mode, bpm, inten, ev, sp)
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                               "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", f"{outdir}/s{idx}.mp4"],
                              stdin=subprocess.PIPE)
        for f in range(N):
            ff.stdin.write(self.frame(f / FPS).tobytes())
        ff.stdin.close()
        ff.wait()


# ------------------------------------------------------------------ builders
def stars(seed=1, n=90):
    r = np.random.default_rng(seed)
    return [(int(r.uniform(0, W)), int(r.uniform(0, H * 0.6)), r.uniform(0.3, 1)) for _ in range(n)]


def draw_stars(img, st, t):
    for (x, y, k) in st:
        b = int(255 * k * (0.7 + 0.3 * math.sin(t * 2 + x)))
        img[y:y + 2, x:x + 2] = (b, b, b)
