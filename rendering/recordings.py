"""Recording controls and movie library inside the Fun menu."""
from datetime import datetime
import logging
import time

import pygame

import config
import gameplay_recordings as movies
from rendering.fonts import get_font
from rendering.menu_components import Button, draw_buttons
from utils.replay import SPEEDS


class Recordings:
    def __init__(self):
        self.open = self.armed = False
        self.recorder = self.player = None
        self.speed_index = 0
        self.notice_until = 0

    def notify(self, text):
        self.notice = text
        self.notice_until = time.monotonic() + 2.5

    def browse(self):
        self.open = True
        self.index = 0
        self.files = []
        try:
            self.files = sorted(movies.DIRECTORY.glob('*.mp4'), reverse=True)
        except OSError:
            self.notify('Could not read recordings')
        self.labels = []
        for path in self.files:
            stamp, _, level = path.stem.partition(' Level ')
            try:
                date = datetime.strptime(stamp, '%Y-%m-%d %H-%M-%S-%f')
            except ValueError:
                self.labels.append(path.stem[:32])
            else:
                self.labels.append(f'Level {level}     {date:%d %b %Y   %H:%M:%S}')

    def navigate(self, step):
        if not self.player:
            self.index = max(0, min(len(self.files) + 1, self.index + step))

    def confirm(self, game):
        if self.player:
            self.player.pause()
        elif self.index == 0:
            self.armed = not self.armed
            if self.armed:
                self.open = False
                game.state = config.STATE_MENU
                self.notify('Recording starts when you play')
        elif self.index == 1:
            self.speed_index = (self.speed_index + 1) % len(SPEEDS)
        else:
            try:
                self.player = movies.Playback(self.files[self.index-2], SPEEDS[self.speed_index],
                                              game.user_settings.sound)
            except Exception:
                logging.exception('Opening recording')
                self.notify('Could not play this recording')

    def back(self):
        if self.player:
            self.player.close()
            self.player = None
        else:
            self.open = False

    def toggle(self, game):
        if self.recorder:
            self.finish()
        else:
            self.armed = False
            try:
                self.recorder = movies.Recorder(game.screen, game.level)
            except Exception:
                logging.exception('Starting recording')
                self.notify('Could not start recording')

    def finish(self):
        if self.recorder:
            recorder, self.recorder = self.recorder, None
            try:
                if recorder.finish():
                    self.notify('Saved to Fun / Recordings')
            except Exception:
                logging.exception('Saving recording')
                self.notify('Could not save recording')

    def overlay(self, game):
        if game.state == config.STATE_PLAYING and self.armed:
            self.toggle(game)
        if self.recorder:
            if game.state in (config.STATE_PLAYING, config.STATE_QUIT_CONFIRM, config.STATE_LEVEL_COMPLETE,
                              config.STATE_TURN, config.STATE_COMPETITION_RESULT):
                try:
                    self.recorder.capture(game.screen)
                except Exception:
                    self.finish()
            else:
                self.finish()
        if self.recorder:
            self.badge(game.screen, 'REC   F8 to stop', (255, 115, 115))
        elif time.monotonic() < self.notice_until:
            self.badge(game.screen, self.notice)

    @staticmethod
    def badge(screen, message, color=(200, 240, 255)):
        text = get_font(max(16, screen.get_height()//42)).render(message, True, color)
        rect = text.get_rect(topright=(screen.get_width()-22, 18))
        pygame.draw.rect(screen, (9, 13, 30), rect.inflate(20, 10), border_radius=6)
        screen.blit(text, rect)

    def draw(self, menu):
        screen = menu.screen
        if self.player:
            try:
                if not self.player.draw(screen):
                    self.back()
                elif self.player.paused:
                    self.badge(screen, 'Paused')
                elif time.monotonic() - self.player.started < 2:
                    self.badge(screen, 'Space: pause    Esc: back')
                return
            except Exception:
                logging.exception('Playing recording')
                self.back()
                self.notify('Playback interrupted')
        width, height = screen.get_size()
        screen.blit(menu.backdrop, (0, 0))
        menu.background.draw(screen)

        def line(font, label, y):
            text = font.render(label, True, (215, 225, 255))
            screen.blit(text, text.get_rect(center=(width//2, round(height*y))))

        line(menu.title_font, 'RECORDINGS', .13)
        labels = ['Cancel next recording' if self.armed else 'Record next game',
                  f'Playback speed    {SPEEDS[self.speed_index]:g}x', *self.labels]
        first = max(0, min(self.index-3, len(labels)-6))
        font = get_font(menu._scaled(32))
        buttons = [Button(label, (width//2, round(height*(.265+i*.097))), font,
                          width=menu._scaled(800), height=round(height*.08))
                   for i, label in enumerate(labels[first:first+6])]
        draw_buttons(screen, buttons, self.index-first, menu.pulse_phase)
        line(menu.notice_font, f'{self.index-1} / {len(self.files)}' if self.index >= 2
             else 'F8 starts or stops recording during play', .875)
