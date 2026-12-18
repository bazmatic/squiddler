"""Cut short candidate clips for the trailer, for a person to pick from, and a page to view them on.

    venv/bin/python -m tools.promo_candidates            # demo-out/promo/candidates/index.html

Creature clips come from tracked takes (tools.record_demo ... --track) in demo-out/promo/species: every frame is scored
for the behaviour its caption claims (Jellies closing on the ship from several sides, a Flocker flock near it, Wallcrawlers
on the rock around it, an Inchworm in reach of it), the best non-overlapping stretches are kept, and each is framed on
the ship and the creatures doing it. Training clips are the lesson clips of tools.demo_video movies, cut at their title
cards."""
import glob, html, json, os, re, subprocess
from pathlib import Path
import numpy as np
import cv2

FPS = 60
CLIP = 5.0                     # seconds per candidate
OUT_W, OUT_H = 960, 600        # review size (16:10)
SPECIES = Path('demo-out/promo/species')
OUT = Path('demo-out/promo/candidates')
PLAYFIELD = (197, 22, 1324, 860)

KINDS = {
    'jellies': ('neural_jelly', 'Jellies flank you in packs'),
    'flockers': ('flocker', 'Flockers swarm and signal each other'),
    'wallcrawlers': ('wallcrawler', 'Wallcrawlers climb the cave and shoot'),
    'inchworms': ('inchworm', 'Inchworms crawl, rear up, leap and bite'),
}
LEVELS = {'jellies': (9, 19, 22, 29), 'flockers': (10, 15, 20, 23), 'wallcrawlers': (11, 17, 21, 32),
          'inchworms': (13, 16, 33, 34)}
PER_KIND = 10


def load_track(path):
    rows = [json.loads(line) for line in open(path)]
    return rows


def score_frames(rows, kind, group):
    """A score per frame for how well it shows the behaviour, and the creatures that show it (for framing)."""
    n = len(rows)
    score = np.zeros(n, np.float32)
    subjects = [None] * n
    prev = {}
    for i, r in enumerate(rows):
        if not r['s']:
            continue
        sx, sy = r['s'][0]
        pts = np.array([(x, y) for t, x, y in r['e'] if t == kind], np.float32).reshape(-1, 2)
        if not len(pts):
            continue
        d = np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)
        if group == 'jellies':
            near = d < 380
            k = int(near.sum())
            if k >= 2:
                ang = np.arctan2(pts[near, 1] - sy, pts[near, 0] - sx)
                spread = 1 - np.hypot(np.cos(ang).mean(), np.sin(ang).mean())      # 1 = all round the ship
                closing = prev.get('d', None)
                appr = 0.0
                if closing is not None:
                    appr = max(0.0, closing - d[near].mean())
                score[i] = k * (0.4 + spread) * (1 + min(appr, 6) / 3)
                prev['d'] = d[near].mean()
            subjects[i] = pts[np.argsort(d)[:min(max(k, 2), 4)]]      # the nearest few: the ones doing it
        elif group == 'flockers':
            near = d < 450
            k = int(near.sum())
            if k >= 2:
                p = pts[near]
                cohesion = 1 / (1 + np.hypot(*(p - p.mean(0)).T).mean() / 120)
                score[i] = k * cohesion
            subjects[i] = pts[np.argsort(d)[:min(max(k, 2), 4)]]      # the nearest few: the ones doing it
        elif group == 'wallcrawlers':
            near = d < 420
            k = int(near.sum())
            score[i] = k * (1.0 if k >= 2 else 0.5)
            subjects[i] = pts[np.argsort(d)[:min(max(k, 2), 4)]]      # the nearest few: the ones doing it
        else:   # inchworms
            j = int(np.argmin(d))
            score[i] = max(0.0, 1 - d[j] / 320) * 3
            subjects[i] = pts[[j]]
    return score, subjects


def windows(score, frames, count, skip=90):
    csum = np.concatenate([[0], np.cumsum(score)])
    taken = []
    for _ in range(count):
        best, bi = 0, None
        for i in range(skip, len(score) - frames, 15):
            if any(i < b and a < i + frames for a, b, _ in taken):
                continue
            s = csum[i + frames] - csum[i]
            if s > best:
                best, bi = s, i
        if bi is None:
            break
        taken.append((bi, bi + frames, best / frames))
    return taken


def smooth(a, sigma=30):
    k = int(sigma * 3)
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2); w /= w.sum()
    pad = np.pad(a, ((k, k),) + ((0, 0),) * (a.ndim - 1), mode='edge')
    if a.ndim == 1:
        return np.convolve(pad, w, 'valid')
    return np.stack([np.convolve(pad[:, j], w, 'valid') for j in range(a.shape[1])], 1)


def framing(rows, subjects, a, b, src_w, widths=(420, 620)):
    """Per frame (cx, cy, width) that holds the ship and the subjects with room round them, smoothed; the width stays
    within `widths`."""
    out = []
    last = None
    for i in range(a, b):
        r = rows[i]
        pts = [tuple(r['s'][0])] if r['s'] else []
        if subjects[i] is not None:
            pts += [tuple(p) for p in subjects[i]]
        if not pts:
            out.append(last); continue
        p = np.array(pts, np.float32)
        x0, y0 = p.min(0) - 120; x1, y1 = p.max(0) + 120
        w = min(max(x1 - x0, (y1 - y0) * OUT_W / OUT_H, widths[0]), widths[1])
        last = ((x0 + x1) / 2, (y0 + y1) / 2, min(w, src_w))
        out.append(last)
    first = next(o for o in out if o is not None)
    out = [o if o is not None else first for o in out]
    return smooth(np.array(out, np.float32), 45)


def cut(src, start, frames, frame_at, dest, caption):
    cap = cv2.VideoCapture(str(src)); cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s',
                           f'{OUT_W}x{OUT_H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast',
                           '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)], stdin=subprocess.PIPE)
    H, W = int(cap.get(4)), int(cap.get(3))
    for i in range(frames):
        ok, f = cap.read()
        if not ok:
            break
        x, y, w, h = frame_at(i, W, H)
        sx, sy = OUT_W / w, OUT_H / h
        m = np.array([[sx, 0, -x * sx], [0, sy, -y * sy]], np.float32)
        img = cv2.warpAffine(f, m, (OUT_W, OUT_H), flags=cv2.INTER_CUBIC if sx >= 1 else cv2.INTER_AREA,
                             borderMode=cv2.BORDER_REPLICATE)
        ff.stdin.write(img.tobytes())
    ff.stdin.close(); ff.wait(); cap.release()


def clamp_window(cx, cy, w, W, H, region):
    x0, y0, x1, y1 = region
    w = min(w, x1 - x0, (y1 - y0) * OUT_W / OUT_H); h = w * OUT_H / OUT_W
    return min(max(cx - w / 2, x0), x1 - w), min(max(cy - h / 2, y0), y1 - h), w, h


def creature_candidates():
    found = {}
    for group, (kind, caption) in KINDS.items():
        cands = []
        for level in LEVELS[group]:
            for take in sorted(glob.glob(str(SPECIES / f'l{level}-t*.track.jsonl'))):
                rows = load_track(take)
                score, subjects = score_frames(rows, kind, group)
                for a, b, s in windows(score, int(CLIP * FPS), 3):
                    cands.append((s, take, a, b, rows, subjects))
        cands.sort(key=lambda c: -c[0])
        found[group] = []
        (OUT / group).mkdir(parents=True, exist_ok=True)
        for n, (s, take, a, b, rows, subjects) in enumerate(cands[:PER_KIND], 1):
            src = take.replace('.track.jsonl', '.mp4')
            fr = framing(rows, subjects, a, b, PLAYFIELD[2] - PLAYFIELD[0])
            name = f'{group[0].upper()}{n}'
            dest = OUT / group / f'{name}.mp4'
            cut(src, a, b - a, lambda i, W, H: clamp_window(*fr[i], W, H, PLAYFIELD), dest, caption)
            found[group].append((name, dest, f'{Path(src).stem} at {a / FPS:.1f}s, score {s:.1f}'))
            print(name, src, a / FPS, flush=True)
    return found


def card_segments(movie):
    """(start, end) frames of each clip in a demo_video movie: the frames between its title cards."""
    cap = cv2.VideoCapture(str(movie)); card = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        b, g, r = (int(v) for v in f[4, 4])
        card.append(abs(r - 14) < 5 and abs(g - 16) < 5 and abs(b - 24) < 5)
    segs, s = [], None
    for n, c in enumerate(card + [True]):
        if not c and s is None:
            s = n
        if c and s is not None:
            segs.append((s, n)); s = None
    return segs


TRAIN_ARENA = (180, 8, 1240, 824)      # the arena in a tools.demo_video frame, right of its lesson label


def motion_framing(path, a, b, width=600):
    """Per frame (cx, cy, width) following the centre of whatever moves in the arena, smoothed."""
    cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    x0, y0, x1, y1 = (v // 4 for v in TRAIN_ARENA)
    prev, out = None, []
    for _ in range(b - a):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (f.shape[1] // 4, f.shape[0] // 4), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1].astype(np.float32)
        d = np.abs(g - prev) if prev is not None else np.zeros_like(g)
        prev = g
        d[d < 12] = 0
        if d.sum() > 200:
            ys, xs = np.nonzero(d); w = d[ys, xs]
            out.append(((xs * w).sum() / w.sum() * 4 + TRAIN_ARENA[0], (ys * w).sum() / w.sum() * 4 + TRAIN_ARENA[1], width))
        else:
            out.append(out[-1] if out else ((TRAIN_ARENA[0] + TRAIN_ARENA[2]) / 2, (TRAIN_ARENA[1] + TRAIN_ARENA[3]) / 2, width))
    while len(out) < b - a:
        out.append(out[-1])
    return smooth(np.array(out, np.float32), 50)


def training_candidates():
    movies = {'inchworm (run342)': ('demo-out/promo/train/inchworm-demo.mp4',
                                    ['Crawl', 'Rear', 'Turn', 'About-face', 'Gap', 'Reach', 'Feed', 'Recover', 'Leap', 'Pursue'])}
    for path in sorted(glob.glob('demo-out/promo/train/run*/*-demo.mp4')):
        run = Path(path).parent.name
        movies[f'{Path(path).stem.replace("-demo", "").replace("_team", "")} ({run})'] = (path, None)
    found = {}
    (OUT / 'training').mkdir(parents=True, exist_ok=True)
    n = 0
    for label, (path, names) in movies.items():
        found[label] = []
        for k, (a, b) in enumerate(card_segments(path)):
            n += 1
            name = f'T{n}'
            dest = OUT / 'training' / f'{name}.mp4'
            b = b - 45                                  # demo_video holds the last frame for 45 frames
            if names:                                   # Inchworm movies are already framed on the worm
                subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{a / FPS:.3f}', '-i', path, '-t',
                                f'{(b - a) / FPS:.3f}', '-vf', f'scale={OUT_W}:-2', '-c:v', 'libx264', '-preset',
                                'veryfast', '-crf', '23', '-an', '-movflags', '+faststart', str(dest)], check=True)
            else:                                       # whole-arena views: follow the moving creatures
                fr = motion_framing(path, a, b)
                cut(path, a, b - a, lambda i, W, H: clamp_window(*fr[i], W, H, TRAIN_ARENA), dest, '')
            what = names[k] if names and k < len(names) else f'clip {k + 1}'
            found[label].append((name, dest, f'{what}, {(b - a) / FPS:.1f}s'))
            print(name, label, what, flush=True)
    return found


def page(creatures, training):
    def section(title, items):
        cells = ''.join(f'<figure><video src="{html.escape(str(p.relative_to(OUT)))}" muted loop autoplay playsinline>'
                        f'</video><figcaption><b>{n}</b> {html.escape(d)}</figcaption></figure>' for n, p, d in items)
        return f'<h2>{html.escape(title)}</h2><div class="grid">{cells}</div>'
    body = ''.join(section(f'{g.capitalize()}: "{KINDS[g][1]}"', items) for g, items in creatures.items())
    body += ''.join(section(f'Training: {label}', items) for label, items in training.items())
    (OUT / 'index.html').write_text(f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Trailer candidates</title>
<style>body{{background:#0b0a14;color:#dde;font:14px system-ui;margin:24px}}h2{{color:#7df;margin-top:36px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:14px}}figure{{margin:0}}
video{{width:100%;border-radius:6px;background:#000}}b{{color:#fd6;font-size:16px;margin-right:6px}}</style></head>
<body><h1>Trailer candidates</h1><p>Tell Claude the numbers you want (e.g. J2, J5, F1, T4). Clips loop. Creature clips are 5 s; training clips are whole lessons, and any part of one can be used.</p>
{body}</body></html>''')


if __name__ == '__main__':
    creatures = creature_candidates()
    training = training_candidates()
    page(creatures, training)
    print(OUT / 'index.html')
