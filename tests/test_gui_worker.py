"""Thread and SQLite lifecycle tests for the C5 GUI worker (Stage C5-R1)."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from app.worker import BackgroundWorker
from feature_store import SQLiteFeatureStore
from tests.c4_test_helpers import normalized


class BackgroundWorkerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.worker = BackgroundWorker()
        self.assertTrue(self.worker.wait_started(1.0))

    def tearDown(self) -> None:
        if self.worker.alive:
            self.worker.request_close(lambda: None)
            self.worker.join(2.0)

    def _drain(self, count: int, timeout: float = 5.0):
        events = []
        deadline = time.monotonic() + timeout
        while len(events) < count and time.monotonic() < deadline:
            events.extend(self.worker.poll())
            if len(events) < count:
                time.sleep(0.01)
        self.assertEqual(len(events), count, f"expected {count} events, got {events!r}")
        return events

    def test_tasks_run_serially_on_one_thread(self) -> None:
        idents: list[int] = []
        order: list[int] = []

        def make(index: int):
            def work():
                idents.append(threading.get_ident())
                order.append(index)
                return index

            return work

        for index in range(3):
            self.assertIsNotNone(self.worker.submit(f"task-{index}", make(index)))
        events = self._drain(3)
        self.assertEqual([event.kind for event in events], ["success"] * 3)
        self.assertEqual([event.result for event in events], [0, 1, 2])
        self.assertEqual(order, [0, 1, 2])
        self.assertEqual(len(set(idents)), 1)
        self.assertEqual(idents[0], self.worker.thread_ident)

    def test_exception_recovery(self) -> None:
        def boom():
            raise RuntimeError("boom")

        self.worker.submit("boom", boom)
        self.worker.submit("ok", lambda: 7)
        events = self._drain(2)
        self.assertEqual(events[0].kind, "error")
        self.assertIsInstance(events[0].error, RuntimeError)
        self.assertEqual(events[1].kind, "success")
        self.assertEqual(events[1].result, 7)
        self.assertTrue(self.worker.alive)

    def test_close_waits_for_running_task(self) -> None:
        started = threading.Event()
        release = threading.Event()
        close_threads: list[int] = []

        def slow():
            started.set()
            release.wait(2.0)
            return "done"

        self.worker.submit("slow", slow)
        self.assertTrue(started.wait(1.0))
        self.assertTrue(
            self.worker.request_close(
                lambda: close_threads.append(threading.get_ident())
            )
        )
        self.assertIsNone(self.worker.submit("late", lambda: 1))
        time.sleep(0.05)
        self.assertEqual(close_threads, [])

        release.set()
        events = self._drain(2)
        self.assertEqual(events[0].kind, "success")
        self.assertEqual(events[0].result, "done")
        self.assertEqual(events[1].kind, "closed")
        self.assertEqual(close_threads, [self.worker.thread_ident])
        self.worker.join(2.0)
        self.assertFalse(self.worker.alive)

    def test_close_error_still_exits(self) -> None:
        def bad_close():
            raise RuntimeError("close failed")

        self.assertTrue(self.worker.request_close(bad_close))
        events = self._drain(1)
        self.assertEqual(events[0].kind, "closed")
        self.assertIsInstance(events[0].error, RuntimeError)
        self.worker.join(2.0)
        self.assertFalse(self.worker.alive)

    def test_closing_rejects_new_tasks(self) -> None:
        self.assertTrue(self.worker.request_close(lambda: None))
        self.assertIsNone(self.worker.submit("late", lambda: 1))
        events = self._drain(1)
        self.assertEqual(events[0].kind, "closed")

    def test_real_sqlite_operations_stay_on_worker_thread(self) -> None:
        with tempfile.TemporaryDirectory() as holder:
            database = Path(holder) / "features.db"
            state: dict[str, object] = {}
            idents: list[int] = []
            vector = normalized(0)

            def create_store():
                idents.append(threading.get_ident())
                store = SQLiteFeatureStore(str(database))
                state["store"] = store
                state["identity"] = store.create_identity("alice")
                return idents[-1]

            def add_feature():
                idents.append(threading.get_ident())
                store = state["store"]
                store.add_feature(
                    state["identity"],
                    vector,
                    checkpoint_sha256="a" * 64,
                    extractor_version="c3-v1",
                    checkpoint_format_version=2,
                )
                return idents[-1]

            def read_features():
                idents.append(threading.get_ident())
                store = state["store"]
                identities = store.list_identities()
                features = store.list_features(state["identity"])
                return len(identities), len(features), idents[-1]

            for label, work in (
                ("create", create_store),
                ("add", add_feature),
                ("read", read_features),
            ):
                self.worker.submit(label, work)
                events = self._drain(1)
                self.assertEqual(events[0].kind, "success", events)
                if label == "read":
                    self.assertEqual(events[0].result[0], 1)
                    self.assertEqual(events[0].result[1], 1)

            def close_store():
                idents.append(threading.get_ident())
                state["store"].close()
                return idents[-1]

            self.assertTrue(self.worker.request_close(close_store))
            events = self._drain(1)
            self.assertEqual(events[0].kind, "closed")
            self.assertEqual(len(set(idents)), 1)
            self.assertEqual(idents[0], self.worker.thread_ident)
            self.worker.join(2.0)
            self.assertFalse(self.worker.alive)


if __name__ == "__main__":
    unittest.main()
