"""Record the game's Demo mode (the Campaign Hunter flying the ship) offscreen to an mp4, with audio.

    venv/bin/python -m tools.record_demo demo-out/demo.mp4 600      # OUT.mp4 SECONDS

1352x878 at 60 fps, a fixed timestep, no real-time pacing: about 14 ms of wall clock per frame, so ten minutes of
video renders in about eight. Audio: pygame's Channels are replaced by a software mixer stepped once per video frame,
so every sound lands on the exact frame it fired. Needs ffmpeg on the PATH. Demo never touches the profile.

    venv/bin/python -m tools.record_demo take.mp4 300 --level 7 --take 2    # one level only, one take of it
    venv/bin/python -m tools.record_demo coop.mp4 60 --coop                 # two ships fly together, both piloted
    venv/bin/python -m tools.record_demo t.mp4 60 --level 19 --track         # also t.track.jsonl: ship and enemy positions per frame

With --level the video holds that level alone (SECONDS is then only a cap) and OUT.json says how it ended. Takes of a
level share its map. The --take number seeds what happens on it, and takes after the first also start the ship on
another heading, without which the pilot often flies the same line again."""
import json, os, random, sys, subprocess, time
import numpy as np
sys.path.insert(0, os.getcwd())
os.environ['AUTOPLAY'] = '1'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
os.environ['SDL_VIDEODRIVER'] = 'dummy'
import pygame
pygame.init()
W, H = 1352, 878
screen = pygame.display.set_mode((W, H), pygame.HIDDEN)
import config
config.SCREEN_WIDTH, config.SCREEN_HEIGHT = W, H
config.SPLASH_ENABLED = False
from game import Game

pygame.mixer.init(frequency=config.SOUND_SAMPLE_RATE, size=-16, channels=2, buffer=512)
RATE = pygame.mixer.get_init()[0]
SPF = RATE // 60            # samples per video frame (44100 -> 735)
_cache = {}
def pcm(sound):
    a = _cache.get(sound)
    if a is None:
        a = pygame.sndarray.array(sound).astype(np.float32) / 32768.0
        if a.ndim == 1: a = np.stack([a, a], 1)
        _cache[sound] = a
    return a

class Chan:
    all = {}
    def __new__(cls, i):
        if i not in cls.all:
            o = super().__new__(cls); o.i = i; o.sound = None; o.data = None; o.pos = 0; o.loops = 0; o.vol = 1.0
            cls.all[i] = o
        return cls.all[i]
    def play(self, sound, loops=0, maxtime=0, fade_ms=0):
        self.sound, self.data, self.pos, self.loops = sound, pcm(sound) * sound.get_volume(), 0, loops
    def stop(self): self.sound = self.data = None
    def fadeout(self, ms): self.stop()
    def get_busy(self): return self.data is not None
    def get_sound(self): return self.sound
    def set_volume(self, v, r=None): self.vol = v
    def get_volume(self): return self.vol
    def mix(self, n):
        out = np.zeros((n, 2), np.float32)
        if self.data is None: return out
        got = 0
        while got < n and self.data is not None:
            take = min(n - got, len(self.data) - self.pos)
            out[got:got + take] = self.data[self.pos:self.pos + take]; got += take; self.pos += take
            if self.pos >= len(self.data):
                if self.loops == 0: self.stop()
                else:
                    self.pos = 0
                    if self.loops > 0: self.loops -= 1
        return out * self.vol

pygame.mixer.Channel = Chan
pygame.mixer.stop = lambda: [c.stop() for c in Chan.all.values()]
pygame.mixer.set_num_channels = lambda n: None
pygame.mixer.get_num_channels = lambda: 16

def mix_frame():
    out = sum(c.mix(SPF) for c in Chan.all.values()) if Chan.all else np.zeros((SPF, 2), np.float32)
    return (np.clip(out, -1, 1) * 32767).astype('<i2').tobytes()

def option(name):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else None


seconds = float(sys.argv[2]); out = sys.argv[1]
level, take = option('--level'), option('--take')
if level is not None:
    config.SETTINGS.autoplay.firstLevel = level
n = int(seconds * 60)
# Set the clock before Game starts its first level. Render speed must not
# change score drain, gun cooldowns, or Demo transition timers.
frame = 0
g = Game(screen, clock=lambda: 1000.0 + frame / 60)
if '--coop' in sys.argv:        # two ships, the second flown by the Campaign Hunter; set on the object, so the profile is untouched
    g.coop = True
    g.race = '--race' in sys.argv
    g.user_settings.player2 = 'hunter'
    g.start_level()
outcome = []        # why the one level ended
if level is not None:
    assert g.level == level
    random.seed(level * 1000 + (take or 1))     # after the level has loaded, which seeds with its own number
    if (take or 1) > 1:
        g.ship.angle = random.uniform(0.0, 360.0)
    over, end_reason = g._autoplay_level_over, g.autoplay.end_reason
    nets = []
    g.autoplay.end_reason = lambda **kw: nets.append(end_reason(**kw)) or nets[-1]

    def level_over(reason=None):
        moved_on = over(reason)
        if moved_on:
            outcome.append(reason or nets[-1])
        return moved_on
    g._autoplay_level_over = level_over
aud = out + '.pcm'
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                       '-r', '60', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
                       '-pix_fmt', 'yuv420p', out + '.v.mp4'], stdin=subprocess.PIPE)
af = open(aud, 'wb')
track = open(os.path.splitext(out)[0] + '.track.jsonl', 'w') if '--track' in sys.argv else None   # where everything is, per frame
t0 = time.time(); levels = []; peak = 0
for i in range(n):
    frame = i
    pygame.event.pump(); g.handle_events(); g.update(1.0)
    if outcome: break       # the next level has loaded: leave it out
    g.draw()
    ff.stdin.write(pygame.image.tobytes(screen, "RGB"))
    if track:
        ships = [(round(p.ship.x), round(p.ship.y)) for p in getattr(g, 'players', []) if p.ship.active] or \
                ([(round(g.ship.x), round(g.ship.y))] if g.ship.active else [])
        track.write(json.dumps({'s': ships, 'e': [(e.type, round(e.get_pos()[0]), round(e.get_pos()[1]))
                                                  for e in g.roster.alive()]}) + '\n')
    b = mix_frame(); af.write(b)
    if not g.running: print('game stopped at frame', i); break
    if not levels or levels[-1][1] != g.level: levels.append((i / 60, g.level))
    written = i + 1
    if i % 3600 == 0: print(f'{i/60:.0f}s level {g.level} wall {time.time()-t0:.0f}s', flush=True)
ff.stdin.close(); ff.wait(); af.close()
if track: track.close()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', out + '.v.mp4', '-f', 's16le', '-ar', str(RATE), '-ac', '2',
                '-i', aud, '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', out], check=True)
os.remove(aud); os.remove(out + '.v.mp4')
print('levels (t, level):', levels)
if level is not None:
    with open(os.path.splitext(out)[0] + '.json', 'w') as fh:
        json.dump({'level': level, 'take': take or 1, 'seconds': round(written / 60, 1),
                   'outcome': outcome[0] if outcome else 'cut off'}, fh)
