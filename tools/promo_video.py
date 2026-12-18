"""Cut the promotional trailer from footage already recorded in demo-out/promo/src and demo-out/promo/train.

    venv/bin/python -m tools.promo_video OUT.mp4              # 1920x1200 (16:10, a laptop screen), 60 fps, silent
    venv/bin/python -m tools.promo_video OUT.mp4 --scale 0.5  # quick draft

The cut is built on a 128 BPM grid (one bar = 1.875 s, 96 bars = 3:00) so a soundtrack at that tempo lands on the cuts.
Every shot's virtual camera follows the action: the frame-to-frame motion of each source is measured once and its centre
of mass, smoothed, steers a zoom and pan. Sources: see SRC below; make them with tools.record_demo (`--coop`, `--race`,
`--level`) and tools.demo_video (run342 training replays, cut at the title cards)."""
import json, os, sys, subprocess
from pathlib import Path
import numpy as np
os.environ['SDL_VIDEODRIVER'] = 'dummy'
import cv2
import pygame

OUT_W, OUT_H = 1920, 1200
FPS = 60
BEAT = 60 / 128
BAR = 4 * BEAT
ROOT = Path('demo-out')
TAKES = ROOT / 'level-takes'
SRC = ROOT / 'promo' / 'src'
TRAIN = ROOT / 'promo' / 'train' / 'inchworm-demo.mp4'
CACHE = ROOT / 'promo' / 'cache'
PLAYFIELD = (197, 22, 1324, 860)        # the cave inside the game frame (the HUD is to its left)
SEGS = json.loads((ROOT / 'promo' / 'segs.json').read_text())
TRAIN_CLIPS = dict(zip(['Crawl', 'Rear', 'Turn', 'About-face', 'Gap', 'Reach', 'Feed', 'Recover', 'Leap', 'Pursue'], SEGS))
TRAIN_ITER = {'Crawl': 679, 'Rear': 676, 'Turn': 651, 'About-face': 679, 'Gap': 678, 'Reach': 676, 'Feed': 670,
              'Recover': 127, 'Leap': 679, 'Pursue': 679}


def take(level, n):
    return TAKES / f'level-{level:02d}-take-{n}.mp4'


# --- measuring a source -------------------------------------------------------------------------------------------

class Source:
    """A video file: its size, its frames in memory (downsized only for measuring), and per-frame motion centre/energy."""

    def __init__(self, path, region=None, skip=(0, 0), frames=None):
        self.path = str(path)
        cap = cv2.VideoCapture(self.path)
        self.w, self.h = int(cap.get(3)), int(cap.get(4))
        self.n = int(cap.get(7))
        cap.release()
        self.frames = frames                # (first, last) usable frame range inside the file (training clips)
        if frames:
            self.n = frames[1] - frames[0]
        self.skip = skip                    # seconds to ignore at the start and end (title/level-complete screens)
        self.valid_region = region or (0, 0, self.w, self.h)
        self.centre, self.energy = self._measure()

    def _measure(self):
        key = CACHE / (Path(self.path).stem + (f'-{self.frames[0]}' if self.frames else '') + '.npz')
        if key.exists():
            d = np.load(key)
            return d['c'], d['e']
        CACHE.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(self.path)
        if self.frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.frames[0])
        x0, y0, x1, y1 = (v // 4 for v in (self.valid_region if self.frames else PLAYFIELD))
        prev = None; c = []; e = []
        for i in range(self.n):
            ok, f = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(cv2.resize(f, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if prev is None:
                prev = g
            d = cv2.absdiff(g, prev)[y0:y1, x0:x1].astype(np.float32)
            prev = g
            d[d < 18] = 0
            tot = float(d.sum())
            if tot > 400:
                ys, xs = np.mgrid[y0:y1, x0:x1]
                c.append(((xs * d).sum() / tot * 4, (ys * d).sum() / tot * 4))
            else:
                c.append(c[-1] if c else ((x0 + x1) * 2, (y0 + y1) * 2))
            e.append(min(tot, 60000.0) / 60000.0)
        c = np.array(c, np.float32); e = np.array(e, np.float32)
        # steer slowly: a heavy Gaussian smoothing over the whole shot, weighted by how much is happening
        np.savez(key, c=c, e=e)
        return c, e

    def smooth_centre(self, a, b, sigma=80):
        """Camera focus for frames a..b: motion centre smoothed over ~1.3 s each way, so the camera glides."""
        seg = self.centre[a:b]
        k = int(sigma * 3)
        win = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2); win /= win.sum()
        pad = np.pad(seg, ((k, k), (0, 0)), mode='edge')
        return np.stack([np.convolve(pad[:, j], win, 'valid') for j in (0, 1)], 1)

    def best_window(self, frames, used):
        """The start frame of the busiest `frames`-long stretch that overlaps no used stretch."""
        lo = int(self.skip[0] * FPS); hi = self.n - int(self.skip[1] * FPS) - frames
        csum = np.concatenate([[0], np.cumsum(self.energy)])
        best, best_i = -1, lo
        for i in range(max(lo, 0), max(hi, lo) + 1, 6):
            if any(i < u1 and u0 < i + frames for u0, u1 in used):
                continue
            s = csum[min(i + frames, len(csum) - 1)] - csum[i]
            if s > best:
                best, best_i = s, i
        return best_i


# --- text ---------------------------------------------------------------------------------------------------------

pygame.font.init()
FONT = 'assets/fonts/ChakraPetch-Bold.ttf'
_text_cache = {}


def text_layer(s, size, colour=(255, 255, 255), glow=(0, 200, 255), spacing=0.0):
    """(rgb float image, alpha float image) of a line of text with a soft glow, cached."""
    key = (s, size, colour, glow, spacing)
    if key in _text_cache:
        return _text_cache[key]
    font = pygame.font.Font(FONT, size)
    glyphs = [font.render(ch, True, (255, 255, 255)) for ch in s]
    gap = int(size * spacing)
    w = sum(g.get_width() for g in glyphs) + gap * (len(s) - 1); h = font.get_height()
    pad = size
    surf = pygame.Surface((w + 2 * pad, h + 2 * pad), pygame.SRCALPHA)
    x = pad
    for g in glyphs:
        surf.blit(g, (x, pad)); x += g.get_width() + gap
    a = pygame.surfarray.array_alpha(surf).T.astype(np.float32) / 255
    glow_a = np.clip(cv2.GaussianBlur(a, (0, 0), size * 0.07) * 0.9 + cv2.GaussianBlur(a, (0, 0), size * 0.25) * 0.5, 0, 0.85)
    rgb = np.zeros(a.shape + (3,), np.float32); rgb[:] = np.array(colour, np.float32) / 255
    gl = np.zeros_like(rgb); gl[:] = np.array(glow, np.float32) / 255
    shadow_a = np.clip(cv2.GaussianBlur(a, (0, 0), size * 0.12) * 1.4, 0, 0.55)
    premult = np.zeros_like(rgb); alpha = shadow_a.copy()                 # dark backing, for busy footage
    premult = gl * glow_a[..., None] + premult * (1 - glow_a)[..., None]; alpha = glow_a + alpha * (1 - glow_a)
    premult = rgb * a[..., None] + premult * (1 - a)[..., None]; out_a = a + alpha * (1 - a)
    out_rgb = premult / np.maximum(out_a, 1e-4)[..., None]
    _text_cache[key] = (out_rgb, out_a)
    return _text_cache[key]


def blend(frame, layer, cx, cy, opacity=1.0, scale=1.0):
    """Alpha-blend an (rgb, alpha) layer centred at (cx, cy) into the float frame (0..1, RGB)."""
    rgb, a = layer
    if scale != 1.0:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = a.shape
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    fx0, fy0 = max(x0, 0), max(y0, 0); fx1, fy1 = min(x0 + w, frame.shape[1]), min(y0 + h, frame.shape[0])
    if fx1 <= fx0 or fy1 <= fy0:
        return
    sub = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
    al = (a[sub] * opacity)[..., None]
    region = frame[fy0:fy1, fx0:fx1]
    region[:] = region * (1 - al) + rgb[sub] * al


logo_img = None


def logo():
    global logo_img
    if logo_img is None:
        img = cv2.imread('assets/title.png', cv2.IMREAD_UNCHANGED)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255
        ys, xs = np.where(img[..., 3] > 0.05)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        logo_img = (img[..., :3], img[..., 3])
    return logo_img


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


# --- shots --------------------------------------------------------------------------------------------------------

class Shot:
    """`bars` of footage from a source, framed by a camera move, with optional captions.

    cam: 'wide' (the whole frame, slow drift), 'push' (slow zoom in), 'follow' (close, tracking the action),
         'reveal' (close, pulling out to the whole cave), 'pan' (mid zoom, sweeping across the action).
    lines: [(text, size, colour, glow, y_fraction, start_beat, end_beat)] captions in beats from the shot's start."""

    def __init__(self, src, beats, cam='follow', lines=(), start=None, speed=1.0, flash=True, z=None, fade=(0, 0),
                 tint=None, dim=0.0, label=None, framer=None):
        self.src, self.beats, self.cam, self.lines = src, beats, cam, lines
        self.start, self.speed, self.flash, self.z, self.fade, self.tint, self.dim = start, speed, flash, z, fade, tint, dim
        self.label = label
        self.framer = framer      # (start, frames) -> per-frame (cx, cy, width): a camera chosen for the subject

    @property
    def frames(self):
        return int(round(self.beats * BEAT * FPS))


class Card:
    """No footage: a held title (text lines over a dark starfield), or the logo."""

    def __init__(self, beats, lines=(), show_logo=False, fade=(8, 8), logo_beat=0, tagline=None):
        self.beats, self.lines, self.show_logo, self.fade, self.logo_beat, self.tagline = beats, lines, show_logo, fade, logo_beat, tagline

    @property
    def frames(self):
        return int(round(self.beats * BEAT * FPS))


_stars = None


def starfield(t):
    global _stars
    rng = np.random.default_rng(7)
    if _stars is None:
        _stars = [(rng.random(), rng.random(), rng.random() * 0.8 + 0.2, rng.random() * 6.28) for _ in range(260)]
    img = np.zeros((OUT_H, OUT_W, 3), np.float32)
    img[:] = (0.03, 0.01, 0.07)
    yy = np.linspace(0, 1, OUT_H)[:, None]
    img += (np.array([0.10, 0.02, 0.18]) * (1 - abs(yy - 0.55) * 1.6).clip(0, 1)[..., None]).astype(np.float32)
    for x, y, b, ph in _stars:
        px = int((x * OUT_W + t * 18 * b) % OUT_W); py = int(y * OUT_H)
        v = b * (0.6 + 0.4 * np.sin(t * 2.5 + ph))
        img[py:py + 3, px:px + 3] = (v, v, min(1.0, v * 1.1))
    return img


def frame_window(src, cx, cy, z, region):
    """The crop (x, y, w, h) of a source for zoom z (1 = the whole width at 16:10) centred as near (cx, cy) as the
    region allows."""
    x0, y0, x1, y1 = region
    w = src.w / z; h = w * OUT_H / OUT_W
    if h > (y1 - y0):
        h = y1 - y0; w = h * OUT_W / OUT_H
    if w > (x1 - x0):
        w = x1 - x0; h = w * OUT_H / OUT_W
    x = min(max(cx - w / 2, x0), x1 - w)
    y = min(max(cy - h / 2, y0), y1 - h)
    return x, y, w, h


def crop_resize(img, x, y, w, h, scale):
    """Sub-pixel crop of img to (x, y, w, h), resized to the output size."""
    ow, oh = int(OUT_W * scale), int(OUT_H * scale)
    sx, sy = ow / w, oh / h
    m = np.array([[sx, 0, -x * sx], [0, sy, -y * sy]], np.float32)
    interp = cv2.INTER_AREA if sx < 1 else cv2.INTER_CUBIC
    return cv2.warpAffine(img, m, (ow, oh), flags=interp if sx >= 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Renderer:
    def __init__(self, out, scale):
        self.scale = scale
        self.ow, self.oh = int(OUT_W * scale), int(OUT_H * scale)
        self.proc = subprocess.Popen(
            ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{self.ow}x{self.oh}',
             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p',
             '-movflags', '+faststart', out], stdin=subprocess.PIPE)
        yy = np.linspace(-1, 1, self.oh)[:, None]; xx = np.linspace(-1, 1, self.ow)[None, :]
        self.vignette = (1 - 0.30 * np.clip(xx ** 2 * 0.8 + yy ** 2 * 0.9, 0, 1.4)).astype(np.float32)[..., None]
        scan = np.ones((self.oh, 1, 1), np.float32)
        scan[1::3] = 0.90
        self.scan = scan

    def bloom(self, f):
        """A soft glow around bright things, applied before captions (which carry their own glow)."""
        small = cv2.resize(f, (self.ow // 4, self.oh // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.GaussianBlur(np.clip(small - 0.55, 0, 1), (0, 0), 2.5 * self.scale + 0.5)
        return f + cv2.resize(glow, (self.ow, self.oh), interpolation=cv2.INTER_LINEAR) * 0.6

    def finish_frame(self, f, flash=0.0, fade=1.0):
        """Retro finish: scanlines and vignette, then flash/fade, and write it."""
        f = f * self.scan * self.vignette
        if flash > 0:
            f = f + flash * (1 - f)
        f = f * fade
        self.proc.stdin.write((np.clip(f, 0, 1) * 255).astype(np.uint8).tobytes())

    def draw_lines(self, f, lines, beat):
        for text, size, colour, glow, yf, b0, b1 in lines:
            if not (b0 <= beat < b1):
                continue
            layer = text_layer(text, int(size * self.scale), colour, glow, 0.06)
            tin = ease_out((beat - b0) / 0.6); tout = 1 - ease((beat - (b1 - 0.5)) / 0.5)
            blend(f, layer, self.ow / 2, self.oh * yf + (1 - tin) * 30 * self.scale, tin * tout, 1.0 + 0.06 * (1 - tin))

    def shot(self, s, used, first_flash=True):
        src = s.src
        n = s.frames
        span = int(n * s.speed)
        taken = used.setdefault(id(src), [])
        a = s.start if s.start is not None else src.best_window(span, taken)
        a = max(0, min(a, src.n - span - 1))
        taken.append((a, a + span))
        focus = src.smooth_centre(a, a + span)
        framed = s.framer(a, span) if s.framer else None      # per frame (cx, cy, width) chosen for this shot
        cap = cv2.VideoCapture(src.path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a + (src.frames[0] if src.frames else 0))
        full = src.valid_region
        play = PLAYFIELD if not src.frames else src.valid_region
        z_wide = 1.0
        cams = {'framed': (1.0, 1.0), 'wide': (1.0, 1.06), 'push': (1.0, 1.2), 'follow': (1.3, 1.45), 'reveal': (1.6, 1.0), 'pan': (1.3, 1.3),
                'hold': (1.0, 1.0)}
        z0, z1 = cams[s.cam]
        if s.z:
            z0, z1 = s.z
        last = None
        read_pos = 0.0
        for i in range(n):
            t = i / max(n - 1, 1)
            want = int(i * s.speed)
            while read_pos <= want:
                ok, fr = cap.read()
                if not ok:
                    fr = last
                last = fr; read_pos += 1
            z = z0 + (z1 - z0) * (ease(t) if s.cam == 'reveal' else t)
            k = int(want)
            cx, cy = focus[min(k, len(focus) - 1)]
            if s.cam == 'push':
                cx = full[0] / 2 + full[2] / 2 + (cx - (full[0] + full[2]) / 2) * 0.4
                cy = full[1] / 2 + full[3] / 2 + (cy - (full[1] + full[3]) / 2) * 0.4
            if s.cam == 'pan':
                u = ease(t); cx = focus[0][0] * (1 - u) + focus[-1][0] * u; cy = focus[0][1] * (1 - u) + focus[-1][1] * u
            if s.cam in ('wide', 'hold'):
                cx, cy = (full[0] + full[2]) / 2, (full[1] + full[3]) / 2
            if framed is not None:
                cx, cy, fw = framed[min(k, len(framed) - 1)]
                z = src.w / fw
            mix = min(max((z - 1.0) / 0.6, 0), 1)
            region = tuple(full[j] * (1 - mix) + play[j] * mix for j in range(4)) if not src.frames else full
            x, y, w, h = frame_window(src, cx, cy, z, region)
            img = crop_resize(fr, x, y, w, h, self.scale)
            f = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            if s.dim:
                f *= 1 - s.dim
            if s.tint:
                f = f * 0.85 + np.array(s.tint, np.float32) * 0.15
            beat = i / FPS / BEAT
            f = self.bloom(f)
            self.draw_lines(f, s.lines, beat)
            if s.label:
                self.draw_label(f, s.label, beat)
            fl = 0.45 * (1 - i / 7) if (s.flash and first_flash and i < 7) else 0.0
            fd = 1.0
            if i < s.fade[0]:
                fd = i / s.fade[0]
            if i >= n - s.fade[1]:
                fd = (n - 1 - i) / s.fade[1]
            self.finish_frame(f, fl, fd)
        cap.release()

    def draw_label(self, f, label, beat):
        a = ease_out(beat / 0.5)
        layer = text_layer(label, int(26 * self.scale), (200, 240, 255), (0, 120, 255), 0.12)
        blend(f, layer, self.ow * 0.5, self.oh * 0.92, a * 0.9)

    def card(self, c, t0):
        n = c.frames
        for i in range(n):
            t = t0 + i / FPS
            f = starfield(t)
            if self.scale != 1:
                f = cv2.resize(f, (self.ow, self.oh), interpolation=cv2.INTER_AREA)
            beat = i / FPS / BEAT
            f = self.bloom(f)
            if c.show_logo and beat >= c.logo_beat:
                lb = beat - c.logo_beat
                a = ease_out(lb / 0.5)
                sc = (self.ow * 0.62 / logo()[0].shape[1]) * (1.5 - 0.5 * ease_out(lb / 0.7))
                pulse = 1 + 0.012 * np.sin(beat * np.pi * 2)
                blend(f, logo(), self.ow / 2, self.oh * 0.40, a, sc * pulse)
                if c.tagline and lb > 1.0:
                    layer = text_layer(c.tagline, int(46 * self.scale), (230, 235, 255), (150, 60, 255), 0.18)
                    blend(f, layer, self.ow / 2, self.oh * 0.60, ease_out((lb - 1.0) / 0.8))
            self.draw_lines(f, c.lines, beat)
            fd = 1.0
            if i < c.fade[0]:
                fd = i / c.fade[0]
            if i >= n - c.fade[1]:
                fd = (n - 1 - i) / max(c.fade[1], 1)
            fl = 0.7 * (1 - (beat - c.logo_beat) / 0.25) if (c.show_logo and 0 <= beat - c.logo_beat < 0.25) else 0.0
            self.finish_frame(f, fl, fd)


# --- the cut ------------------------------------------------------------------------------------------------------

W = (255, 255, 255)
CY = (90, 220, 255)
MG = (255, 120, 230)
YL = (255, 225, 120)
BL = (0, 150, 255)
PK = (255, 40, 200)
OR = (255, 150, 40)
GR = (120, 255, 160)


def tracked(name, group, at):
    """A tracked take in demo-out/promo/species (tools.record_demo --track), framed on the ship and the creatures of
    `group` doing what its caption says, from about `at` seconds in (the stretch picked from tools.promo_candidates)."""
    from tools.promo_candidates import load_track, score_frames, framing, KINDS, SPECIES
    src = Source(SPECIES / f'{name}.mp4')
    rows = load_track(SPECIES / f'{name}.track.jsonl')
    _, subjects = score_frames(rows, KINDS[group][0], group)
    src.pick = max(0, int(at * FPS) - 20)
    src.framer = lambda a, span: framing(rows, subjects, a, min(a + span, len(rows)), PLAYFIELD[2] - PLAYFIELD[0], (780, 1000))
    return src


def trained(movie, clip):
    """One lesson clip of a tools.demo_video movie that shows the whole arena, followed by a camera on what moves."""
    from tools.promo_candidates import card_segments, motion_framing, TRAIN_ARENA
    a, b = card_segments(movie)[clip]
    src = Source(movie, region=TRAIN_ARENA, frames=(a, b - 45))
    src.framer = lambda s, span: motion_framing(movie, a + s, a + s + span, 900)
    return src


def build():
    gp = lambda level, n: Source(take(level, n), skip=(1.5, 5.5))
    s13, s19, s15, s11 = gp(13, 1), gp(19, 13), gp(15, 15), gp(11, 1)
    s17, s18, s10, s7, s12, s14 = gp(17, 9), gp(18, 1), gp(10, 1), gp(7, 2), gp(12, 1), gp(14, 3)
    c13, c19, c12 = (Source(SRC / f'coop-{n}.mp4', skip=(1.0, 5.0)) for n in (13, 19, 12))
    r9 = Source(SRC / 'race-9.mp4', skip=(1.0, 5.0))
    tw = lambda name: Source(TRAIN, region=(0, 0, 1280, 762), frames=(int(TRAIN_CLIPS[name][0] + 6), int(TRAIN_CLIPS[name][1] - 45)))
    T = {k: tw(k) for k in TRAIN_CLIPS}
    inch, jel, wall, flock = (tracked(t, g, at) for t, g, at in
                              (('l34-t2', 'inchworms', 12.75), ('l9-t1', 'jellies', 2.0), ('l17-t2', 'wallcrawlers', 20.0),
                               ('l10-t2', 'flockers', 2.0)))
    jelly_train = trained('demo-out/promo/train/run171/jelly_team-demo.mp4', 0)
    flock_train = trained('demo-out/promo/train/run196/flocker_team-demo.mp4', 1)

    seq = []
    B = lambda bars: bars * 4
    # 48 bars at 128 BPM = 90 s
    # Cold open (4 bars) ------------------------------------------------------------------------------------------------
    seq += [Shot(s13, B(1), 'push', fade=(40, 0), start=60)]
    seq += [Shot(s19, 4, 'follow', [('FLY.', 120, W, CY, 0.5, 0.2, 3.8)]),
            Shot(s10, 4, 'follow', [('SHOOT.', 120, W, MG, 0.5, 0.2, 3.8)]),
            Shot(s14, 4, 'follow', [('SURVIVE.', 120, W, OR, 0.5, 0.2, 3.8)])]
    seq += [Card(B(2), show_logo=True, logo_beat=0.0, tagline='THE CAVE FIGHTS BACK', fade=(0, 10))]
    # They learned (11 bars) ------------------------------------------------------------------------------------------
    seq += [Shot(T['Recover'], B(3), 'hold', [('NOBODY PROGRAMMED THESE CREATURES.', 62, W, CY, 0.16, 0.4, 5.6),
                                                ('THEY LEARNED.', 100, YL, OR, 0.84, 6.0, 11.6)],
                 label='EARLY IN TRAINING', dim=0.25, fade=(20, 0), z=(1.0, 1.1))]
    for k, cap in [('Crawl', 'LEARNED TO CRAWL'), ('Rear', 'LEARNED TO REAR UP'), ('Leap', 'LEARNED TO LEAP')]:
        seq += [Shot(T[k], B(1), 'hold', [(cap, 78, W, GR, 0.13, 0.2, 3.7)],
                     label=f'TRAINING ITERATION {TRAIN_ITER[k]}', z=(1.0, 1.08))]
    seq += [Shot(jelly_train, B(2), 'framed', [('JELLIES LEARNED TO ROUTE ROUND ROCK', 70, W, GR, 0.13, 0.4, 7.6)],
                 label='JELLY TRAINING RUN', framer=jelly_train.framer),
            Shot(flock_train, B(2), 'framed', [('FLOCKERS LEARNED TO FLY AS ONE', 70, W, GR, 0.13, 0.4, 7.6)],
                 label='FLOCKER TRAINING RUN', framer=flock_train.framer),
            Shot(T['Pursue'], B(1), 'push', [('AND TO HUNT', 78, W, GR, 0.13, 0.2, 3.7)],
                 label=f'TRAINING ITERATION {TRAIN_ITER["Pursue"]}')]
    # They hunt you (14 bars) -----------------------------------------------------------------------------------------
    seq += [Card(B(1), [('NOW THEY HUNT YOU.', 100, W, PK, 0.5, 0.2, 3.8)], fade=(10, 6))]
    species = [(inch, 'INCHWORMS', 'crawl, rear up, leap and bite', 3), (jel, 'JELLIES', 'hunt in packs, closing in from every side', 3),
               (wall, 'WALLCRAWLERS', 'learned to steer with the recoil of their own guns', 4),
               (flock, 'FLOCKERS', 'fly as a flock and signal each other', 3)]
    for src, name, what, bars in species:
        seq += [Shot(src, B(bars), 'framed', [(name, 110, W, CY, 0.12, 0.3, B(bars) - 0.5),
                                              (what, 44, (210, 225, 255), BL, 0.21, 1.0, B(bars) - 0.5)],
                     start=src.pick, framer=src.framer)]
    # Multiplayer (5 bars) --------------------------------------------------------------------------------------------
    seq += [Card(B(1), [('BRING A FRIEND.', 110, W, OR, 0.5, 0.2, 3.8)], fade=(10, 6))]
    seq += [Shot(c13, B(2), 'follow', [('CO-OP', 120, W, BL, 0.12, 0.3, 7.5), ('two ships, one cave, shared fate', 44, (220, 230, 255), BL, 0.22, 0.8, 7.5)]),
            Shot(r9, B(2), 'follow', [('RACE', 120, W, OR, 0.12, 0.3, 7.5), ('first to the exit takes the points', 44, (255, 230, 200), OR, 0.22, 0.8, 7.5)])]
    # Finale montage (8 bars) -----------------------------------------------------------------------------------------
    fin = [s13, T['Leap'], s19, c13, s17, T['Pursue'], s15, r9, s10, s11, s18, c19, s12, s7, s14, c12]
    for i, src in enumerate(fin):
        seq += [Shot(src, 2, 'follow' if i % 3 else 'pan', [('LEARNED.', 130, W, MG, 0.5, 0.0, 1.9)] if i == 0 else
                     [('HUNTED.', 130, W, CY, 0.5, 0.0, 1.9)] if i == 4 else [('SURVIVE.', 130, W, OR, 0.5, 0.0, 1.9)] if i == 8 else [])]
    # End card (4 bars) -----------------------------------------------------------------------------------------------
    seq += [Card(B(4), show_logo=True, logo_beat=1.0, tagline='THE CAVE IS ALIVE', fade=(0, 30))]
    return seq


def main():
    out = sys.argv[1]
    scale = float(sys.argv[sys.argv.index('--scale') + 1]) if '--scale' in sys.argv else 1.0
    seq = build()
    total = sum(s.frames for s in seq)
    print(f'{len(seq)} shots, {total / FPS:.1f} s ({total / FPS / BAR:.1f} bars)', flush=True)
    r = Renderer(out, scale)
    used = {}
    done = 0
    for s in seq:
        if isinstance(s, Card):
            r.card(s, done / FPS)
        else:
            r.shot(s, used)
        done += s.frames
        print(f'{done / FPS:6.1f}s', flush=True)
    r.proc.stdin.close(); r.proc.wait()
    print('wrote', out)


if __name__ == '__main__':
    main()
