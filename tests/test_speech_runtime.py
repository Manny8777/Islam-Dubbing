"""The three analysis lanes overlap, while unloading and same-model calls remain safe."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import threading
import unittest

spec = importlib.util.spec_from_file_location("model_runtime", Path(__file__).parents[1] / "services/speech/model_runtime.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ModelRuntime = module.ModelRuntime


class SpeechRuntimeTests(unittest.TestCase):
    def test_models_overlap_and_unload_waits_for_every_model(self):
        runtime = ModelRuntime()
        ready = threading.Barrier(4)
        release = threading.Event()
        unloaded = threading.Event()

        def model(name):
            with runtime.operation(name):
                ready.wait(3)
                self.assertTrue(release.wait(3))

        def unload():
            with runtime.exclusive():
                self.assertEqual(runtime.active, 0)
                unloaded.set()

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(model, name) for name in ("addon", "whisper", "diarize")]
            try:
                ready.wait(3)
                self.assertTrue(runtime.busy)
                with runtime.exclusive(blocking=False) as acquired:
                    self.assertFalse(acquired)
                finish = pool.submit(unload)
                self.assertFalse(unloaded.wait(.03))
            finally:
                release.set()
            for future in futures: future.result(timeout=3)
            finish.result(timeout=3)
        self.assertTrue(unloaded.is_set())
        self.assertFalse(runtime.busy)

    def test_same_model_never_runs_two_calls_together_and_error_releases_lane(self):
        runtime = ModelRuntime()
        active = peak = 0
        guard = threading.Lock()
        entered, release = threading.Event(), threading.Event()

        def call(fail=False):
            nonlocal active, peak
            with runtime.operation("whisper"):
                with guard:
                    active += 1
                    peak = max(peak, active)
                try:
                    entered.set()
                    self.assertTrue(release.wait(3))
                    if fail: raise ValueError("inference failed")
                finally:
                    with guard: active -= 1

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(call, True)
            self.assertTrue(entered.wait(3))
            second = pool.submit(call)
            release.set()
            with self.assertRaises(ValueError): first.result(timeout=3)
            second.result(timeout=3)
        self.assertEqual(peak, 1)
        with runtime.exclusive() as acquired: self.assertTrue(acquired)
        self.assertFalse(runtime.busy)


if __name__ == "__main__": unittest.main()
