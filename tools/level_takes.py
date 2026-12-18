"""Record several takes of single Demo levels in parallel, each with a small preview, to pick the best from.

    venv/bin/python -m tools.level_takes 1-20 1-3          # levels, takes
    venv/bin/python -m tools.level_takes 7,12 4-6          # more takes of two levels

Writes demo-out/level-takes/level-NN-take-T.mp4 (full size), .json (length and how it ended) and
preview/level-NN-take-T.mp4. See tools/record_demo.py."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path('demo-out/level-takes')


def numbers(text):
    """'1-3,7' -> [1, 2, 3, 7]"""
    spans = [part.split('-') for part in text.split(',')]
    return [n for span in spans for n in range(int(span[0]), int(span[-1]) + 1)]


def record(job):
    level, take = job
    name = f'level-{level:02d}-take-{take}'
    full = OUT / f'{name}.mp4'
    subprocess.run([sys.executable, '-m', 'tools.record_demo', str(full), '300', '--level', str(level),
                    '--take', str(take)], check=True, capture_output=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(full), '-vf', 'scale=676:440,fps=30',
                    '-c:v', 'libx264', '-preset', 'medium', '-crf', '30', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
                    '-b:a', '64k', '-movflags', '+faststart', str(OUT / 'preview' / f'{name}.mp4')], check=True)
    print(name, json.loads((OUT / f'{name}.json').read_text()), flush=True)


if __name__ == '__main__':
    (OUT / 'preview').mkdir(parents=True, exist_ok=True)
    jobs = [(level, take) for level in numbers(sys.argv[1]) for take in numbers(sys.argv[2])]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(record, jobs))
    print('done', len(jobs))
