"""Local gameplay movies. Replay never creates a Game or touches a player's progress."""
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from queue import Queue, SimpleQueue, Empty, Full
from threading import Thread
import time

import pygame

DIRECTORY = Path.home() / 'Squiddler' / 'Recordings'
FPS = 30


class Recorder:
    """Keep encoding off the game thread. Under load, skip frames, never game updates."""

    def __init__(self, screen, level):
        import av
        from pygame._sdl2.mixer import set_post_mix

        DIRECTORY.mkdir(parents=True, exist_ok=True)
        self.path = DIRECTORY / f'{datetime.now():%Y-%m-%d %H-%M-%S-%f} Level {level}.mp4'
        self.temp = self.path.with_suffix('.part')
        self.frames = Queue(maxsize=4)
        self.samples = SimpleQueue()
        self.error = None
        self.last = -1
        self.size = screen.get_size()
        self.mixer = pygame.mixer.get_init()
        self.rate = self.mixer[0] if self.mixer else None
        self.writer = av.open(str(self.temp), 'w', format='mp4')
        try:
            self.video = self.writer.add_stream('libx264', rate=FPS)
            self.video.width, self.video.height = (n - n % 2 for n in self.size)
            self.video.pix_fmt = 'yuv420p'
            self.video.options = {'preset': 'ultrafast', 'crf': '18', 'threads': '3'}
            if self.mixer:
                if self.mixer[1:] != (-16, 2):
                    raise ValueError('Recording requires 16-bit stereo')
                self.audio = self.writer.add_stream('aac', rate=self.rate)
                self.audio.layout = 'stereo'
                self.audio.bit_rate = 192000
            self.writer.start_encoding()
            self.worker = Thread(target=self._encode, name='game-recording')
            self.started = time.monotonic()
            if self.mixer:
                set_post_mix(self._sound)
            self.worker.start()
        except Exception:
            if self.mixer:
                set_post_mix(None)
            self.writer.close()
            self.temp.unlink(missing_ok=True)
            raise

    def _sound(self, mixer, samples):
        # SDL audio thread: no encoding or mixer calls while the audio device is locked.
        self.samples.put((time.monotonic() - self.started, bytes(samples)))

    def capture(self, screen):
        pts = 0 if self.last < 0 else int((time.monotonic() - self.started) * FPS)
        if self.error:
            raise self.error
        if pts > self.last and not self.frames.full():
            self.frames.put_nowait((pts, pygame.image.tobytes(screen, 'RGB')))
            self.last = pts

    def _write(self, stream, frame):
        for packet in stream.encode(frame):
            self.writer.mux(packet)

    def _encode(self):
        import av
        import numpy as np
        count = 0
        try:
            with self.writer:
                while True:
                    item = self.frames.get()
                    if self.mixer:
                        while True:
                            try:
                                elapsed, data = self.samples.get_nowait()
                            except Empty:
                                break
                            # A delayed audio device can miss buffers. Anchor the mix to the same
                            # clock as the picture, allowing two buffers of scheduling jitter.
                            gap = round(elapsed * self.rate) - count - len(data)//4
                            if gap > self.rate // 30:
                                data = bytes(4 * gap) + data
                            elif gap < -self.rate // 30:
                                data = data[-4 * gap:]
                                if not data:
                                    continue
                            samples = np.frombuffer(data, dtype='<i2').reshape(1, -1)
                            audio = av.AudioFrame.from_ndarray(samples, format='s16', layout='stereo')
                            audio.sample_rate = self.rate
                            audio.pts, audio.time_base = count, Fraction(1, self.rate)
                            count += audio.samples
                            self._write(self.audio, audio)
                    if item is None:
                        break
                    pts, pixels = item
                    w, h = self.size
                    rgb = np.frombuffer(pixels, np.uint8).reshape(h, w, 3)
                    frame = av.VideoFrame.from_ndarray(rgb[:h-h%2, :w-w%2], format='rgb24')
                    frame.pts, frame.time_base = pts, Fraction(1, FPS)
                    self._write(self.video, frame)
                self._write(self.video, None)
                if self.mixer:
                    self._write(self.audio, None)
        except Exception as exc:
            self.error = exc

    def finish(self):
        from pygame._sdl2.mixer import set_post_mix
        if self.mixer:
            set_post_mix(None)
        while self.worker.is_alive():
            try:
                self.frames.put(None, timeout=.1)
                break
            except Full:
                continue
        self.worker.join()
        if self.error or self.last < 0:
            self.temp.unlink(missing_ok=True)
            if self.error:
                raise self.error
            return None
        self.temp.replace(self.path)
        return self.path


class Playback:
    """Read ahead one frame and two short sound buffers, regardless of movie length."""

    def __init__(self, path, speed, sound):
        import av
        self.speed = speed
        self.paused = False
        self.channel = self.audio = None
        self.movie = av.open(str(path))
        try:
            self.frames = self.movie.decode(video=0)
            self.next = next(self.frames)
            self.image = None
            mixer = pygame.mixer.get_init()
            if sound and mixer and self.movie.streams.audio:
                self.audio = av.open(str(path))
                self.sounds = self._buffers(mixer[0])
                self.channel = pygame.mixer.find_channel(True)
                self._feed()
            self.started = time.monotonic()
        except Exception:
            self.close()
            raise

    def _buffers(self, rate):
        import av
        # Send more samples to the fixed-rate device for slow motion.
        convert = av.AudioResampler(format='s16', layout='stereo', rate=int(rate/self.speed),
                                    frame_size=rate//8)
        for frame in self.audio.decode(audio=0):
            for chunk in convert.resample(frame):
                yield pygame.mixer.Sound(buffer=chunk.to_ndarray().tobytes())
        for chunk in convert.resample(None):
            yield pygame.mixer.Sound(buffer=chunk.to_ndarray().tobytes())

    def _feed(self):
        if self.channel and not self.channel.get_queue():
            sound = next(self.sounds, None)
            if sound:
                self.channel.queue(sound)

    def pause(self):
        now = time.monotonic()
        if self.paused:
            self.started += now - self.pause_time
            if self.channel:
                self.channel.unpause()
        else:
            self.pause_time = now
            if self.channel:
                self.channel.pause()
        self.paused = not self.paused

    def draw(self, screen):
        if not self.paused:
            self._feed()
        elapsed = ((self.pause_time if self.paused else time.monotonic()) - self.started) * self.speed
        frame = None
        while self.next is not None and self.next.time <= elapsed:
            frame = self.next
            self.next = next(self.frames, None)
        if frame is not None:
            size = frame.width, frame.height
            surface = pygame.image.frombytes(frame.to_ndarray(format='rgb24').tobytes(), size, 'RGB')
            self.rect = surface.get_rect().fit(screen.get_rect())
            self.image = pygame.transform.scale(surface, self.rect.size)
            self.end = frame.time + 1/FPS
        screen.fill((0, 0, 0))
        if self.image:
            screen.blit(self.image, self.rect)
        return self.next is not None or elapsed < self.end

    def close(self):
        if self.channel:
            self.channel.stop()
        if self.audio:
            self.audio.close()
        self.movie.close()
