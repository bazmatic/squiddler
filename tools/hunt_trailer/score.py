"""Original 46-second stereo score for The Hunt, at 120 BPM."""

import numpy as np

R = 48000
rng = np.random.default_rng(716)


def time(d):
    return np.arange(round(d * R)) / R


def freq(m):
    return 440 * 2 ** ((m - 69) / 12)


def sin(x):
    return np.sin(x * 2 * np.pi)


def music(duration):
    out = np.zeros((R * duration, 2))

    def hit(t, x, g, pan=0, echo=False):
        i = round(t * R)
        n = min(len(x), len(out) - i)
        if n <= 0:
            return
        y = x[:n] * g * np.minimum(1, np.arange(n)[::-1] / 400)
        out[i : i + n] += y[:, None] * np.sqrt([1 - pan, 1 + pan])
        if echo:
            for j in range(1, 5):
                hit(t + j * 0.375, x, g * 0.42**j, (-1) ** j * 0.68)

    def noise(x):
        w = rng.normal(size=len(x))
        return np.diff(w, prepend=0) * 0.45

    def bell(t, m, g, p=0):
        x = time(1.1)
        a = x * freq(m)
        hit(
            t,
            (sin(a + 0.13 * sin(a * 2.01) * np.exp(-9 * x)) + 0.26 * sin(a * 2.007))
            * np.exp(-6 * x)
            * np.minimum(1, x * 280),
            g,
            p,
            True,
        )

    def kick(t, g):
        x = time(0.48)
        hit(
            t,
            (sin(48 * x - 4.8 * np.exp(-38 * x) - 0.38 * np.exp(-190 * x)) + 0.17 * noise(x) * np.exp(-150 * x))
            * np.exp(-10 * x),
            g,
        )

    def snap(t, g):
        x = time(0.28)
        hit(
            t,
            (
                noise(x) * (0.6 + 0.5 * sin(x * 71) * np.exp(-30 * x))
                + 0.55 * sin(184 * x - 0.85 * np.exp(-70 * x)) * np.exp(-24 * x)
            )
            * np.exp(-16 * x),
            g,
        )

    def sweep(t, d):
        x = time(d)
        y = rng.normal(size=len(x))
        y = np.convolve(y, np.ones(14) / 5, "same")
        hit(t, (y * 0.4 + sin(100 * x + 250 * x * x / d) * 0.26) * np.exp(6 * (x / d - 1)), 0.24, 0.12)

    for t in [0, 2, 5, 8, 14.5, 19, 26, 31, 36, 42]:
        x = time(2.6)
        hit(t, sin(39 * x - 6 * np.exp(-14 * x)) * np.exp(-2 * x), 0.53)
        hit(t, np.convolve(rng.normal(size=len(x)), np.ones(42) / 10, "same") * np.exp(-2.6 * x), 0.22, -0.35)
    for t, m in [
        (0, 76),
        (0.75, 83),
        (1.5, 78),
        (2, 76),
        (2.75, 83),
        (3.5, 90),
        (4, 71),
        (5, 64),
        (6, 71),
        (6.75, 74),
        (7.5, 78),
    ]:
        bell(t, m, 0.15)
    for t, d in [(3.5, 1.5), (6.5, 1.47), (13, 1.5), (17, 2), (25, 1), (29.5, 1.5), (39, 1.95)]:
        sweep(t, d)
    for b, root in enumerate([28, 24, 31, 26, 28, 24, 31, 26, 24, 28, 26, 28, 24, 28, 31, 24, 26]):
        t = 8 + b * 2
        for a in [0, 0.75, 1, 1.75] if b < 4 or 9 <= b < 11 else [0, 0.5, 1, 1.5]:
            if b != 16 or a < 1:
                kick(t + a, 0.62)
        for a in [0.5, 1.5]:
            if b != 16 or a < 1:
                snap(t + a, 0.39)
        for j in range(16):
            a = j / 8
            if b == 16 and a >= 1:
                break
            x = time(0.17)
            hit(
                t + a,
                noise(x) * np.exp(-(26 if j % 4 == 2 else 84) * x),
                0.097 if j % 2 == 0 else 0.043,
                0.36 * (-1) ** j,
            )
            if j in [0, 3, 5, 6, 8, 10, 11, 14]:
                x = time(0.29 if j in [0, 6, 11] else 0.143)
                f = freq(root + (12 if j in [5, 14] else 0))
                y = np.tanh(1.6 * sin(x * f) + 0.53 * sin(2 * x * f) + 0.33 * sin(3.01 * x * f))
                hit(t + a, y * np.minimum(1, 110 * x) * np.exp(-5 * x), 0.29)
        chord = {28: [64, 67, 71, 78], 24: [60, 64, 67, 74], 31: [59, 62, 67, 71], 26: [62, 66, 69, 76]}[root]
        x = time(1.94 if b != 16 else 1)
        for i, m in enumerate(chord):
            a = x * freq(m)
            hit(
                t,
                (sin(a) + sin(a * 1.004) + 0.4 * sin(2 * a))
                * np.minimum(1, x * 6)
                * (0.5 - 0.33 * np.cos(4 * np.pi * x))
                * np.minimum(1, (x[-1] - x) * 5),
                0.046,
                (i - 1.5) / 2,
            )
        for j in [0, 3, 6] if b < 4 or 9 <= b < 11 else [0, 2, 3, 5, 6]:
            if b == 16 and j >= 4:
                break
            bell(t + j / 4, chord[[0, 2, 1, 3, 2, 0, 3, 1][j]] + 12, 0.074, (-1) ** j * 0.33)
    for j in range(4):
        snap(40.5 + j * 0.125, 0.09 + j * 0.035)
    # Return to the opening figure as the ship escapes.
    for t, m in [(41, 76), (41.375, 83), (41.75, 78), (42, 76), (42.75, 83), (43.5, 78), (44, 76)]:
        bell(t, m, 0.108)
    for t, g in [(0.25, 0.062), (4.7, 0.12), (5, 0.16), (7.77, 0.08), (41.72, 0.1)]:
        x = time(0.48)
        hit(t, sin(1060 * x - 16 * np.exp(-32 * x)) * np.exp(-19 * x), g, 0.32, True)
    for j, m in enumerate([52, 59, 64, 67, 78, 83]):
        bell(42 + j * 0.075, m, 0.19)
    x = time(4)
    hit(42, (sin(x * 82.4) + 0.55 * sin(x * 123.47) + 0.4 * sin(x * 164.9)) * np.exp(-0.9 * x), 0.22)
    return out
