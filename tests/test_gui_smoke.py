"""Smoke and shutdown tests for the Stage C5 Tkinter GUI."""

from __future__ import annotations

import logging
import threading
import time
import unittest
from unittest import mock

try:
    import tkinter as tk
except Exception as exc:  # pragma: no cover - platform dependent
    tk = None
    _TK_ERROR = exc
else:
    _TK_ERROR = None

from app.config import AppConfig
from app.gui import FaceRecognitionApp


class _FakeController:
    def __init__(self) -> None:
        self.calls = []
        self.closed = False
        self.close_thread: int | None = None

    def close(self) -> None:
        self.closed = True
        self.close_thread = threading.get_ident()


def _logger() -> logging.Logger:
    logger = logging.getLogger("test.gui")
    logger.handlers = [logging.NullHandler()]
    logger.propagate = False
    return logger


@unittest.skipIf(tk is None, f"tkinter unavailable: {_TK_ERROR}")
class GuiSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:  # pragma: no cover - headless
            self.skipTest(f"Tk display unavailable: {exc}")
        self.root.withdraw()
        self.controller = _FakeController()
        self.app = FaceRecognitionApp(
            self.root, controller=self.controller, logger=_logger()
        )

    def tearDown(self) -> None:
        if not self.app._closed:
            self.app._begin_close()
            self._pump(lambda: self.app._closed, timeout=3.0)
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _pump(self, predicate, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                self.root.update()
            except tk.TclError:
                return bool(predicate())
            if predicate():
                return True
            time.sleep(0.01)
        return bool(predicate())

    def test_constructs_tabs_and_initial_state(self) -> None:
        self.assertEqual(len(self.app.notebook.tabs()), 5)
        self.assertEqual(str(self.app.single_button["state"]), "disabled")
        self.assertEqual(str(self.app.verify_button["state"]), "disabled")
        self.assertEqual(str(self.app.search_button["state"]), "disabled")
        self.assertEqual(str(self.app.config_button["state"]), "normal")
        self.assertTrue(self.app._worker.started)

    def test_initial_config_prefills_fields(self) -> None:
        config = AppConfig(
            checkpoint_path="model.pt",
            detector_path="det.onnx",
            database_path="features.db",
            device="cpu",
        )
        top = tk.Toplevel(self.root)
        top.withdraw()
        app = FaceRecognitionApp(
            top,
            controller=_FakeController(),
            initial_config=config,
            logger=_logger(),
        )
        try:
            self.assertEqual(app.checkpoint_var.get(), "model.pt")
            self.assertEqual(app.detector_var.get(), "det.onnx")
            self.assertEqual(app.database_var.get(), "features.db")
            self.assertEqual(app.device_var.get(), "cpu")
        finally:
            app.shutdown(timeout=2.0)

    def test_cancel_file_dialog_does_not_trigger_inference(self) -> None:
        with mock.patch("app.gui.filedialog.askopenfilename", return_value=""):
            self.app._choose_image(
                self.app.single_path_var, self.app.single_preview_label
            )
        self.assertEqual(self.app.single_path_var.get(), "")
        self.assertEqual(self.controller.calls, [])

    def test_close_runs_controller_close_on_worker_thread(self) -> None:
        self.app._on_close()
        self.assertTrue(self._pump(lambda: self.app._closed))
        self.assertTrue(self.controller.closed)
        self.assertEqual(self.controller.close_thread, self.app._worker.thread_ident)

    def test_close_during_task_waits_for_worker_then_closes(self) -> None:
        started = threading.Event()
        release = threading.Event()
        task_threads: list[int] = []

        def slow_work():
            task_threads.append(threading.get_ident())
            started.set()
            release.wait(2.0)
            return "done"

        self.app._run_async("slow", slow_work, lambda result: None)
        self.assertTrue(started.wait(1.0))
        with mock.patch("app.gui.messagebox.askyesno", return_value=True):
            self.app._on_close()
        time.sleep(0.05)
        self.assertFalse(self.controller.closed)
        self.assertTrue(self.app._closing)

        release.set()
        self.assertTrue(self._pump(lambda: self.app._closed))
        self.assertTrue(self.controller.closed)
        self.assertEqual(self.controller.close_thread, self.app._worker.thread_ident)
        self.assertEqual(task_threads, [self.app._worker.thread_ident])

    def test_cancel_close_keeps_app_usable(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def slow_work():
            started.set()
            release.wait(2.0)
            return "done"

        self.app._run_async("slow", slow_work, lambda result: None)
        self.assertTrue(started.wait(1.0))
        with mock.patch("app.gui.messagebox.askyesno", return_value=False):
            self.app._on_close()
        self.assertFalse(self.app._closing)
        self.assertFalse(self.app._closed)

        release.set()
        self.assertTrue(self._pump(lambda: not self.app._busy))
        self.assertFalse(self.app._closing)
        self.assertFalse(self.app._closed)


if __name__ == "__main__":
    unittest.main()
