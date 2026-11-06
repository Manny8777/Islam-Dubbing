"""Independent analysis lanes; unloading waits until every in-flight model call finishes."""
from contextlib import contextmanager
import threading


class ModelRuntime:
    def __init__(self):
        self.condition = threading.Condition()
        self.lanes = {}
        self.active = 0
        self.unloading = False
        self.writers = 0
        self.load_lock = threading.Lock()

    @property
    def busy(self):
        with self.condition:
            return self.active > 0 or self.unloading

    @contextmanager
    def operation(self, name):
        with self.condition:
            while self.unloading or self.writers:
                self.condition.wait()
            lane = self.lanes.setdefault(name, threading.Lock())
            self.active += 1
        try:
            with lane:
                yield
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()

    @contextmanager
    def exclusive(self, blocking=True):
        acquired = False
        with self.condition:
            if blocking or not (self.active or self.unloading or self.writers):
                self.writers += 1
                try:
                    while self.active or self.unloading:
                        self.condition.wait()
                    self.unloading = acquired = True
                finally:
                    self.writers -= 1
        try:
            yield acquired
        finally:
            if acquired:
                with self.condition:
                    self.unloading = False
                    self.condition.notify_all()
