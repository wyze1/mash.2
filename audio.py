"""Synthesised score and sound effects (numpy only)."""
import numpy as np
from scipy.io import wavfile

SR = 44100
rng = np.random.default_rng(7)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def add(buf, start, sig):
    i = int(start * SR)
    if i >= len(buf): return
    j = min(len(buf), i + len(sig))
    buf[i:j] += sig[: j - i]


def tone(f, dur, harm=(1, .5, .33, .25), atk=0.01, rel=0.3, decay=None):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = sum(a * np.sin(2 * np.pi * f * (k + 1) * t) for k, a in enumerate(harm))
    env = np.minimum(1, t / atk) * np.minimum(1, (dur - t) / rel)
    if decay: env = env * np.exp(-t * decay)
    return s * env


def pad(freqs, dur, amp):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.zeros(n)
    for f in freqs:
        for det in (-0.4, 0.0, 0.4):
            ff = f * (1 + det * 0.004)
            s += np.sin(2 * np.pi * ff * t) + 0.4 * np.sin(2 * np.pi * ff * 2 * t) + 0.15 * np.sin(2 * np.pi * ff * 3 * t)
    env = np.minimum(1, t / 1.2) * np.minimum(1, (dur - t) / 1.2)
    return s * env * amp / (len(freqs) * 3)


def noise_burst(dur, decay, lp=0.5):
    n = int(dur * SR)
    x = rng.standard_normal(n)
    y = np.zeros(n)
    acc = 0.0
    for i in range(0, n):
        acc += lp * (x[i] - acc)
        y[i] = acc
    return y * np.exp(-np.arange(n) / SR * decay)


def noise_fast(dur, decay):
    n = int(dur * SR)
    x = rng.standard_normal(n)
    k = np.ones(8) / 8
    x = np.convolve(x, k, "same")
    return x * np.exp(-np.arange(n) / SR * decay)


def sweep(f0, f1, dur, amp=1.0, decay=3.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 + (f1 - f0) * (t / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * amp * np.exp(-t * decay) * np.minimum(1, t / 0.02)


def sfx(kind):
    if kind == "portal":
        s = sweep(180, 1500, 0.5, 0.6, 4) + 0.3 * noise_fast(0.5, 5)
        return s * 0.7
    if kind == "enter":
        return (sweep(1200, 200, 0.35, 0.6, 5) + 0.25 * noise_fast(0.35, 8)) * 0.7
    if kind == "break":
        return noise_fast(0.18, 18) * 0.9 + 0.3 * tone(90, 0.18, (1,), 0.001, 0.05, 20)
    if kind == "place":
        return tone(260, 0.09, (1, .4), 0.001, 0.05, 25) * 0.6
    if kind == "button":
        return np.concatenate([tone(880, 0.12, (1,), 0.005, 0.05), tone(1320, 0.2, (1,), 0.005, 0.1)]) * 0.35
    if kind == "door":
        return (sweep(90, 60, 0.9, 0.7, 2.2) + 0.2 * noise_fast(0.9, 3)) * 0.8
    if kind == "shot":
        return sweep(300, 2400, 0.22, 0.5, 8)
    if kind == "rise":
        return (sweep(80, 400, 2.5, 0.5, 0.2) + 0.3 * noise_fast(2.5, 0.6)) * 0.7
    if kind == "lens":
        return tone(1100, 0.08, (1, .3), 0.002, 0.04, 30) * 0.25
    if kind == "crack":
        return (noise_fast(0.25, 14) * 0.8 + sweep(900, 200, 0.25, 0.4, 10)) * 0.9
    if kind == "bank":
        return np.concatenate([tone(1568, 0.09, (1, .5), 0.002, 0.04), tone(2093, 0.35, (1, .5, .2), 0.002, 0.25, 6)]) * 0.4
    if kind == "whoosh":
        return (noise_fast(0.7, 2.5) * np.sin(np.linspace(0, np.pi, int(0.7 * SR))) + sweep(600, 150, 0.7, 0.2, 2)) * 0.6
    if kind == "alarm":
        return np.concatenate([tone(f, 0.25, (1, .3), 0.005, 0.05) for f in (880, 660) * 4]) * 0.3
    if kind == "rift":
        return (sweep(60, 900, 1.6, 0.5, 0.8) + sweep(1200, 80, 1.6, 0.4, 0.8) + 0.4 * noise_fast(1.6, 1.2)) * 0.7
    if kind == "roar":
        n = int(1.8 * SR)
        t = np.arange(n) / SR
        s = np.sin(2 * np.pi * (70 + 25 * np.sin(t * 9)) * t) * (1 + 0.6 * np.sin(2 * np.pi * 31 * t))
        return (s * 0.5 + noise_fast(1.8, 1.0) * 0.5) * np.minimum(1, t / 0.1) * np.exp(-t * 1.2) * 0.9
    if kind == "thud":
        return tone(60, 0.4, (1, .5), 0.002, 0.2, 9) * 0.9 + noise_fast(0.4, 25) * 0.3
    if kind == "radio":
        return noise_fast(0.15, 12) * 0.25 + np.pad(tone(1500, 0.06, (1,), 0.002, 0.03, 30), (0, int(0.15 * SR) - int(0.06 * SR))) * 0.2
    if kind == "beep":
        return tone(1320, 0.07, (1,), 0.002, 0.03, 20) * 0.25
    return np.zeros(100)


def echo(x, delays=(0.23, 0.41, 0.67), gains=(0.35, 0.22, 0.12)):
    out = x.copy()
    for d, g in zip(delays, gains):
        k = int(d * SR)
        out[k:] += x[:-k] * g
    return out


def music(dur, root, mode, bpm, intensity, sparse=False):
    buf = np.zeros(int(dur * SR) + SR * 3)
    beat = 60.0 / bpm
    if mode == "maj":
        chords = [(0, 4, 7), (7, 11, 14), (9, 12, 16), (5, 9, 12)]
        scale = [0, 2, 4, 7, 9, 12, 14, 16]
    elif mode == "dor":
        chords = [(0, 3, 7), (5, 9, 12), (10, 14, 17), (7, 10, 14)]
        scale = [0, 2, 3, 7, 9, 12, 14, 15]
    else:
        chords = [(0, 3, 7), (8, 12, 15), (3, 7, 10), (10, 14, 17)]
        scale = [0, 3, 5, 7, 10, 12, 15, 17]
    bar = beat * 4
    nbars = int(dur / bar) + 1
    r = np.random.default_rng(root)
    for bi in range(nbars):
        t0 = bi * bar
        ch = chords[bi % 4]
        add(buf, t0, pad([mtof(root + c) for c in ch], bar + 0.5, 0.55))
        add(buf, t0, tone(mtof(root - 12 + ch[0]), bar, (1, .3), 0.02, 0.4) * 0.35)
        steps = 8 if not sparse else 4
        for s in range(steps):
            if sparse and r.random() < 0.3: continue
            m = root + 12 + ch[int(r.integers(0, 3))] + (12 if r.random() < 0.25 else 0)
            add(buf, t0 + s * bar / steps, tone(mtof(m), 0.6, (1, .4, .2), 0.003, 0.2, 5.0) * 0.28)
        if intensity > 0.5:
            for q in range(8):
                add(buf, t0 + q * bar / 8, noise_fast(0.05, 60) * 0.08 * (1 if q % 2 else 0.5))
            add(buf, t0, tone(55, 0.25, (1,), 0.002, 0.15, 14) * 0.7)
            add(buf, t0 + bar / 2, tone(55, 0.25, (1,), 0.002, 0.15, 14) * 0.6)
    return echo(buf[: int(dur * SR)])


def build(path, dur, root, mode, bpm, intensity, events, sparse=False):
    buf = music(dur, root, mode, bpm, intensity, sparse)
    full = np.zeros(int(dur * SR) + SR * 3)
    for t, k in events:
        add(full, t, sfx(k))
    full = full[: len(buf)] * 0.9
    mix = buf + full
    mix /= max(1e-6, np.abs(mix).max()) / 0.8
    n = len(mix)
    fade = int(SR * 0.8)
    mix[:fade] *= np.linspace(0, 1, fade)
    mix[-fade:] *= np.linspace(1, 0, fade)
    st = np.stack([mix, np.roll(mix, 40)], axis=1)
    wavfile.write(path, SR, (st * 32767).astype(np.int16))
