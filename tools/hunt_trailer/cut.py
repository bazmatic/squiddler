"""Render the player cut. See tools/hunt_trailer/README.md for the local media layout."""

from pathlib import Path
import cv2 as cv
import numpy as np
import json
import subprocess as sp
import sys
import os
import pygame
from .score import music, R

D = Path("demo-out/hunt-player")
P = Path("demo-out/promo")
# Camera keys in playfield coordinates (240 x 178), at half-second intervals.
sources = json.loads((D / "sources.json").read_text())
shots = [
    ("train", 91.1, 5, []),
    (
        "11",
        177.5,
        5,
        [
            (105.9, 72, 80),
            (111, 65, 81),
            (118, 59, 82),
            (122, 55, 84),
            (125, 53, 87),
            (134, 53, 91),
            (140, 52, 94),
            (144, 53, 99),
            (148, 54, 101),
            (149, 55, 103),
            (149, 56, 106),
        ],
    ),
    (
        "20",
        21.65,
        4.5,
        [
            (120, 86, 144),
            (117, 85, 144),
            (112, 92, 132),
            (110, 98, 121),
            (118, 101, 116),
            (127, 103, 111),
            (131, 110, 105),
            (134, 123, 103),
            (136, 135, 102),
            (128, 142, 99),
        ],
    ),
    (
        "16",
        21,
        4.5,
        [
            (102, 51, 132),
            (102, 53, 125),
            (100, 57, 130),
            (98, 55, 135),
            (97, 51, 135),
            (93, 55, 137),
            (89, 54, 145),
            (87, 49, 148),
            (91, 46, 142),
            (97, 47, 139),
        ],
    ),
    (
        "11",
        71,
        4,
        [
            (118, 84, 202),
            (115, 88, 187),
            (111, 94, 166),
            (107, 99, 142),
            (107, 105, 110),
            (105, 110, 100),
            (96, 111, 93),
            (87, 110, 100),
            (77, 110, 115),
        ],
    ),
    (
        "11",
        149.55,
        3,
        [
            (107, 135, 118),
            (118, 134, 115),
            (131, 132, 111),
            (143, 124, 111),
            (151, 115, 102),
            (164, 112, 102),
            (171, 106, 110),
        ],
    ),
    (
        "11",
        115.5,
        5,
        [
            (70, 126, 157),
            (66, 131, 145),
            (62, 132, 142),
            (58, 135, 131),
            (59, 140, 118),
            (72, 144, 106),
            (83, 145, 95),
            (95, 147, 101),
            (107, 146, 112),
            (120, 146, 119),
            (140, 144, 129),
        ],
    ),
    (
        "20",
        7.15,
        2.5,
        [(124, 104, 108), (125, 103, 111), (132, 100, 114), (148, 94, 107), (166, 92, 106), (183, 93, 108)],
    ),
    ("15", 31.28, 2.5, [(72, 83, 143), (73, 81, 155), (73, 79, 166), (75, 77, 178), (78, 75, 189), (83, 76, 198)]),
    (
        "20",
        67.5,
        3,
        [
            (200, 34, 116),
            (198, 47, 117),
            (197, 62, 112),
            (195, 76, 111),
            (190, 82, 123),
            (187, 84, 139),
            (181, 87, 150),
        ],
    ),
    (
        "20",
        83.74,
        3,
        [
            (133, 41, 133),
            (130, 40, 130),
            (126, 39, 124),
            (124, 37, 114),
            (121, 35, 110),
            (120, 32, 98),
            (123, 25, 79),
        ],
    ),
    ("end", 0, 4, []),
]


def path(s):
    return P / "train/inchworm-demo.mp4" if s == "train" else Path.home() / "Squiddler" / "Recordings" / sources[s]


def sound():
    a = music(46)
    i = 0
    for s, start, d, w in shots:
        n = int(d * R)
        if s not in ("train", "end"):
            buf = sp.check_output(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-ss",
                    str(start),
                    "-i",
                    str(path(s)),
                    "-t",
                    str(d),
                    "-ac",
                    "2",
                    "-ar",
                    str(R),
                    "-f",
                    "f32le",
                    "-",
                ]
            )
            y = np.frombuffer(buf, "<f4").reshape(-1, 2)[:n]
            m = len(y)
            env = np.minimum(1, np.minimum(np.arange(m) / 550, np.arange(m)[::-1] / 2300))
            a[i : i + m] += np.tanh(y * min(6, 0.115 / (np.std(y) + 0.0001))) * env[:, None] * 0.55
        i += n
    assert i == len(a)
    a *= np.minimum(1, np.arange(i)[::-1, None] / 34000)
    (0.92 * np.tanh(1.35 * a)).astype("<f4").tofile(D / "mix.raw")


if "audio" in sys.argv:
    sound()
    sys.exit()
os.environ["SDL_VIDEODRIVER"] = "dummy"
pygame.font.init()
full = "full" in sys.argv
W, H, F = (1920, 1080, 30) if full else (768, 432, 10)
cv.setNumThreads(3)


def place(im, obj, x, y, width, opacity=1):
    w = round(width * W)
    h = round(w * obj.shape[0] / obj.shape[1])
    obj = cv.resize(obj, (w, h), interpolation=cv.INTER_AREA)
    left = round(x * W - w / 2)
    t = round(y * H - h / 2)
    dst = im[t : t + h, left : left + w]
    a = obj[:, :, 3:4].astype("f") * (opacity / 255)
    dst[:] = dst * (1 - a) + obj[:, :, :3] * a


def label(s, col, gap):
    font = pygame.font.Font("assets/fonts/ChakraPetch-Bold.ttf", 128)
    surf = pygame.Surface((5000, 210), pygame.SRCALPHA)
    i = 0
    for ch in s:
        glyph = font.render(ch, True, col)
        surf.blit(glyph, (i, 0))
        i += glyph.get_width() + gap
    return np.frombuffer(
        pygame.image.tobytes(surf.subsurface(surf.get_bounding_rect()), "BGRA"), np.uint8
    ).reshape(surf.get_bounding_rect().height, -1, 4)


logo = cv.imread("assets/title.png", -1)
y, x = np.where(logo[:, :, 3] > 20)
logo = logo[y.min() : y.max() + 1, x.min() : x.max() + 1]
ice = (113, 237, 255)
white = (242, 248, 255)
lines = [
    label(s, c, g)
    for s, c, g in [
        ("WE TRAINED THEM", white, 4),
        ("TO HUNT.", ice, 1),
        ("NOW THEY HUNT", white, 4),
        ("YOU.", ice, 1),
        ("PLAY NOW", white, 20),
        ("macOS    /    WINDOWS", ice, 13),
    ]
]


def camera(keys, d):
    pts = np.array(keys, dtype=float)
    axis = np.arange(len(pts)) * 0.5
    t = np.arange(round(d * F)) / F
    k = np.hanning(2 * round(0.32 * F) + 1)
    k /= k.sum()
    return np.array(
        [np.convolve(np.pad(np.interp(t, axis, c), len(k) // 2, mode="edge"), k, "valid") for c in pts.T]
    ).T


def footage(s, start, d):
    import av

    with av.open(str(path(s))) as movie:
        video = movie.streams.video[0]
        video.thread_count = 3
        movie.seek(int(start / video.time_base), stream=video)
        frames = movie.decode(video=0)
        frame = next(frames)
        for j in range(round(d * F)):
            target_time = start + j / F * (0.7 if s == "train" else 1)
            while frame.time < target_time - 0.0166:
                frame = next(frames)
            yield frame.to_ndarray(format="bgr24")


def smooth(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def target(im, x, y, r, t, strength):
    if strength <= 0:
        return
    X, Y, R = round(W * x), round(H * y), round(W * r)
    overlay = im.copy()
    for i in range(4):
        ang = i * 90 + 26 * t
        cv.ellipse(overlay, (X, Y), (R, R), ang, -26, 26, ice[::-1], max(1, round(W / 680)), cv.LINE_AA)
        a = np.deg2rad(i * 90)

        def pt(z):
            return (round(X + R * z * np.cos(a)), round(Y + R * z * np.sin(a)))

        cv.line(overlay, pt(1.1), pt(1.23), white[::-1], max(1, W // 960), cv.LINE_AA)
    cv.addWeighted(overlay, strength, im, 1 - strength, 0, im)


def copy(im, t, index):
    f = smooth(t / 0.24) * smooth(((5 if index == 0 else 2.55) - t) / 0.32)
    if not f:
        return
    x = 0.079 - 0.014 * (1 - f)
    cv.rectangle(
        im, (round(W * x), round(H * 0.347)), (round(W * (x + 0.055 * f)), round(H * 0.352)), (245, 217, 85), -1
    )
    for obj, y, ht in [(lines[index], 0.438, 0.051), (lines[index + 1], 0.56, 0.108)]:
        w = ht * H / W * obj.shape[1] / obj.shape[0]
        place(im, obj, x + w / 2, y, w, f)


gy, gx = np.mgrid[-1:1:270j, -1:1:480j]


def gaussian(x, y, w, h):
    return np.exp(-(((gx - x) / w) ** 2) - ((gy - y) / h) ** 2)


blue = gaussian(-0.32, -0.26, 0.73, 0.48)
violet = gaussian(0.33, 0.04, 0.67, 0.48)
bg = np.stack([21 + 40 * blue + 47 * violet, 5 + 24 * blue + 6 * violet, 6 + 3 * blue + 29 * violet], 2)
rng = np.random.default_rng(34)
stars = rng.uniform(-0.65, 0.65, (320, 2))
grade = np.clip((np.arange(256) / 255) ** 0.92 * 276 - 6, 0, 255)
lut = np.stack([grade * 0.96 + 7, grade * 0.99 + 2, grade * 0.98 + 2], 1).reshape(256, 1, 3).astype("uint8")
shade = np.clip((0.555 - np.arange(W) / W) / 0.115, 0, 1)
shade = shade * shade * (3 - 2 * shade)
left = np.tile((shade * 250).astype("uint8"), (H, 1))
ink = np.full((H, W, 3), (20, 6, 6), np.uint8)


def wash(im, f):
    alpha = cv.convertScaleAbs(left, alpha=f)
    alpha = cv.cvtColor(alpha, cv.COLOR_GRAY2BGR)
    cv.add(cv.multiply(im, 255 - alpha, scale=1 / 255), cv.multiply(ink, alpha, scale=1 / 255), im)


def title(t):
    im = cv.resize(bg.astype("uint8"), (W, H), interpolation=cv.INTER_CUBIC)
    for k, (x, y) in enumerate(stars * (1 + 0.025 * t - 0.15 * np.exp(-6 * t))):
        b = int((0.62 + 0.33 * np.sin(k + 2 * t)) * (55 + k % 111))
        cv.circle(
            im, (int((x + 0.5) * W), int((y + 0.5) * H)), 1, (b, int(0.86 * b), int(0.65 * b)), -1, cv.LINE_AA
        )
    target(im, 0.5, 0.44, 0.055 + 0.35 * (1 - np.exp(-3.9 * t)), t, 0.55 * np.exp(-3 * t))
    place(im, logo, 0.5, 0.423, 0.66 + 0.024 * t / 4 + 0.044 * np.exp(-9 * t), smooth(t / 0.18))
    f = smooth((t - 0.36) / 0.38)
    place(im, lines[4], 0.5, 0.7 + 0.018 * (1 - f), 0.164, f)
    place(im, lines[5], 0.5, 0.777 + 0.018 * (1 - f), 0.193, f)
    return cv.convertScaleAbs(im, alpha=smooth((4 - t) / 0.4))


# View width in playfield units (240 is the full cave). Follow only part of
# the camera path so the ship can fly across the frame instead of sitting still.
views = {
    10: (182, 197),
    14.5: (185, 176),
    19: (211, 157),
    23: (166, 157),
    26: (190, 164),
    31: (200, 190),
    33.5: (204, 226),
    36: (174, 202),
    39: (201, 139),
}
out = D / ("wide.mp4" if full else "wide-preview.mp4")
proc = sp.Popen(
    [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(F),
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        str(out),
    ],
    stdin=sp.PIPE,
)
offset = 0
for s, start, d, keys in shots:
    if s != "end":
        frames = footage(s, start, d)
        if keys:
            cam = camera(keys, d)
    for j in range(round(d * F)):
        t = j / F
        u = t / d
        if s == "end":
            im = title(t)
        else:
            img = next(frames)
            if s == "train":
                img[752:] = img[751:752]
                clock = 4 * u
                k = smooth((clock - 0.2) / 3.8)
                w = 1450 - 900 * smooth((clock - 1.2) / 2.8)
                tx = 813 + 51 * u
                ty = 123 + 130 * u
                cx = tx - w * (0.365 - 0.148 * smooth((clock - 2.65) / 1.35))
                cy = ty + w * 9 / 16 * (0.295 - 0.258 * k)
            else:
                x, y, span = cam[j]
                if offset == 5:
                    pull = smooth((t - 0.28) / 2.65)
                    x += 7 * pull
                    span = 80 + 78 * pull
                else:
                    start_width, end_width = views[offset]
                    span = start_width + (end_width - start_width) * smooth(u)
                    x = 0.52 * x + 0.48 * cam[len(cam) // 2, 0]
                    y = 0.73 * y + 0.27 * cam[len(cam) // 2, 1]
                cx = 197 + x * 1127 / 240
                cy = 22 + y * 838 / 178
                w = span * 1127 / 240
                cx = np.clip(cx, 200 + w / 2, 1320 - w / 2)
                cy = np.clip(cy, 26 + w * 9 / 32, 854 - w * 9 / 32)
                if offset == 5:
                    tx = 197 + np.interp(t, [0, 0.5, 1, 1.5, 2], [123.3, 128, 136, 135, 144]) * 1127 / 240
                    ty = 22 + np.interp(t, [0, 0.5, 1, 1.5, 2], [70, 65, 63, 56, 54]) * 838 / 178
            z = W / w
            im = cv.warpAffine(
                img,
                np.float32([[z, 0, W / 2 - z * cx], [0, z, H / 2 - z * cy]]),
                (W, H),
                flags=cv.INTER_LINEAR,
                borderMode=cv.BORDER_CONSTANT,
                borderValue=(17, 4, 8),
            )
            im = cv.LUT(im, lut)
            if offset < 6 and offset + t < 7.86:
                f = 1 if offset == 0 else smooth((2.85 - t) / 0.8)
                wash(im, f * smooth((5 - t) / 0.68) if offset == 0 else f)
                copy(im, t, 0 if offset == 0 else 2)
                radius = 0.041 + 0.015 * k if offset == 0 else 0.056 + 0.044 * smooth(t / 1.8)
                target(
                    im,
                    0.5 + (tx - cx) / w,
                    0.5 + (ty - cy) * z / H,
                    radius,
                    t + (4 if offset else 0),
                    0.82 * (smooth((t - 0.28) / 0.4) if offset == 0 else smooth((1.7 - t) / 1.4)),
                )
            if offset == 39 and t > 2.8:
                im = cv.convertScaleAbs(im, alpha=smooth((3 - t) / 0.2))
        proc.stdin.write(im.tobytes())
    if s != "end":
        frames.close()
    offset += d
    print(offset, flush=True)
proc.stdin.close()
assert proc.wait() == 0
