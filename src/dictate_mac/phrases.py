"""Split captured blocks into complete, ordered phrases at pauses."""

from collections import deque

import numpy as np


class Phrases:
    def __init__(self):
        self.cursor = 0
        self.open = []
        self.quiet = 0
        self.pending = deque()

    def feed(self, blocks):
        for block in blocks:
            self.cursor += 1
            active = np.mean(np.square(block)) >= 0.004 ** 2
            if active or self.open:
                self.open.append(block)
                self.quiet = 0 if active else self.quiet + 1
                if self.quiet >= 2:
                    self.finish()

    def finish(self):
        if self.open:
            self.pending.append(self.open)
            self.open = []
        self.quiet = 0


class PhraseTarget:
    """Once an observed change makes output unsafe, hold every later phrase."""

    def __init__(self, target, held):
        self.target = target
        self.held = held

    @property
    def pid(self):
        return self.target.pid

    def is_current(self):
        if self.held.is_set():
            return False
        if self.target is None or not self.target.can_insert():
            self.held.set()
        return not self.held.is_set()
