"""Tests for the single-thread web service (Stage C5-R2)."""

from __future__ import annotations

import logging
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.config import AppConfig
from app.controller import IdentitySummary, RecognitionController, SystemStatus
from app.errors import NotConfiguredError
from app.services import WebFaceService
from feature_store import SQLiteFeatureStore
from tests.c4_test_helpers import make_meta, make_result, normalized

QUERY = normalized(0)


def _logger() -> logging.Logger:
    logger = logging.getLogger("test.web.service")
    logger.handlers = [logging.NullHandler()]
    logger.propagate = False
    return logger


class RecordingController:
    def __init__(self) -> None:
        self.thread_ids: list[int] = []
        self.configured = False
        self.closed = False

    def configure(self, config: AppConfig) -> SystemStatus:
        self.thread_ids.append(threading.get_ident())
        self.configured = True
        meta = make_meta()
        return SystemStatus(
            checkpoint_sha256=meta.sha256,
            checkpoint_format_version=meta.format_version,
            checkpoint_epoch=meta.epoch,
            checkpoint_global_step=meta.global_step,
            embedding_dim=meta.embedding_dim,
            extractor_version=meta.extractor_version,
            device=config.device,
        )

    def analyze_image(self, path):
        self.thread_ids.append(threading.get_ident())
        return make_result(QUERY)

    def verify(self, image_a, image_b, *, threshold):
        self.thread_ids.append(threading.get_ident())
        return "verify"

    def search(self, image, *, top_k=5, threshold, skip_incompatible=False):
        self.thread_ids.append(threading.get_ident())
        return "search"

    def list_identities(self):
        self.thread_ids.append(threading.get_ident())
        return [IdentitySummary("id-1", "alice", 1)]

    def create_identity(self, name: str) -> str:
        self.thread_ids.append(threading.get_ident())
        return "id-1"

    def register_face(self, identity_id, image_path):
        self.thread_ids.append(threading.get_ident())
        return "register"

    def close(self) -> None:
        self.thread_ids.append(threading.get_ident())
        self.closed = True


class BlockingListController(RecordingController):
    def __init__(self) -> None:
        super().__init__()
        self.list_started = threading.Event()
        self.list_release = threading.Event()
        self.order: list[str] = []

    def list_identities(self):
        self.order.append("business_start")
        self.list_started.set()
        self.list_release.wait(2.0)
        self.order.append("business_end")
        self.thread_ids.append(threading.get_ident())
        return [IdentitySummary("id-1", "alice", 1)]

    def close(self) -> None:
        self.order.append("close")
        super().close()


class BlockingCloseController(RecordingController):
    def __init__(self) -> None:
        super().__init__()
        self.close_started = threading.Event()
        self.close_release = threading.Event()
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        self.close_started.set()
        self.close_release.wait(2.0)
        super().close()


class RaceController(RecordingController):
    def __init__(self) -> None:
        super().__init__()
        self.order: list[str] = []

    def list_identities(self):
        self.order.append("business")
        self.thread_ids.append(threading.get_ident())
        return [IdentitySummary("id-1", "alice", 1)]

    def close(self) -> None:
        self.order.append("close")
        super().close()


class CountingCloseController(RecordingController):
    def __init__(self) -> None:
        super().__init__()
        self.close_calls = 0
        self._count_lock = threading.Lock()

    def close(self) -> None:
        with self._count_lock:
            self.close_calls += 1
        super().close()


class TrackingLock:
    """Lock wrapper that reports when another thread waits for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.contended = threading.Event()

    def __enter__(self):
        if self._lock.locked():
            self.contended.set()
        self._lock.acquire()
        return self

    def __exit__(self, *exc_info) -> bool:
        self._lock.release()
        return False


class WebFaceServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._holder = tempfile.TemporaryDirectory()
        self.root = Path(self._holder.name)
        self.checkpoint = self.root / "last.pt"
        self.detector = self.root / "det_500m.onnx"
        self.checkpoint.write_bytes(b"checkpoint")
        self.detector.write_bytes(b"onnx")
        self.database = self.root / "features.db"

    def tearDown(self) -> None:
        self._holder.cleanup()

    def _config(self) -> AppConfig:
        return AppConfig(
            checkpoint_path=str(self.checkpoint),
            detector_path=str(self.detector),
            database_path=str(self.database),
            device="cpu",
        )

    def test_start_and_close_use_one_worker_thread(self) -> None:
        controller = RecordingController()
        service = WebFaceService(
            self._config(),
            controller_factory=lambda: controller,
            logger=_logger(),
        )
        status = service.start()
        self.assertTrue(status.ready)
        self.assertTrue(status.model_loaded)
        self.assertTrue(status.database_loaded)
        self.assertTrue(controller.configured)
        self.assertEqual(len(controller.thread_ids), 1)

        service.close()
        self.assertTrue(controller.closed)
        self.assertEqual(len(controller.thread_ids), 2)
        self.assertEqual(len(set(controller.thread_ids)), 1)
        self.assertTrue(service.closed)

    def test_concurrent_calls_serialize_on_one_thread(self) -> None:
        controller = RecordingController()
        service = WebFaceService(
            self._config(),
            controller_factory=lambda: controller,
            logger=_logger(),
        )
        service.start()
        ids: list[int] = []
        active = 0
        max_active = 0
        lock = threading.Lock()

        def work():
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            ids.append(threading.get_ident())
            time.sleep(0.02)
            with lock:
                active -= 1
            return threading.get_ident()

        try:
            with ThreadPoolExecutor(max_workers=8) as clients:
                results = list(clients.map(lambda _: service.call(work), range(8)))
        finally:
            service.close()

        self.assertEqual(len(set(results)), 1)
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(max_active, 1)
        self.assertEqual(results[0], controller.thread_ids[0])
        self.assertNotEqual(results[0], threading.get_ident())

    def test_initialization_failure_is_degraded_and_rejects_calls(self) -> None:
        service = WebFaceService(None, logger=_logger())
        status = service.start()
        self.assertFalse(status.ready)
        self.assertIsNotNone(status.error)
        with self.assertRaises(NotConfiguredError):
            service.call(lambda: 1)
        service.close()

    def test_close_waits_for_running_call(self) -> None:
        controller = RecordingController()
        service = WebFaceService(
            self._config(),
            controller_factory=lambda: controller,
            logger=_logger(),
        )
        service.start()
        started = threading.Event()
        release = threading.Event()

        def slow():
            started.set()
            release.wait(2.0)
            return "done"

        client = threading.Thread(target=lambda: service.call(slow))
        client.start()
        self.assertTrue(started.wait(1.0))
        closer = threading.Thread(target=service.close)
        closer.start()
        time.sleep(0.05)
        self.assertFalse(controller.closed)
        release.set()
        client.join(2.0)
        closer.join(2.0)
        self.assertFalse(client.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertTrue(controller.closed)
        self.assertEqual(len(set(controller.thread_ids)), 1)

    def test_business_task_submitted_before_close_finishes(self) -> None:
        controller = BlockingListController()
        service = WebFaceService(
            self._config(),
            controller_factory=lambda: controller,
            logger=_logger(),
        )
        service.start()
        result: dict[str, object] = {}

        def business() -> None:
            try:
                result["value"] = service.list_identities()
            except Exception as exc:  # noqa: BLE001 - asserted below
                result["error"] = exc

        client = threading.Thread(target=business)
        client.start()
        self.assertTrue(controller.list_started.wait(1.0))
        close_attempted = threading.Event()

        def do_close() -> None:
            close_attempted.set()
            service.close()

        closer = threading.Thread(target=do_close)
        closer.start()
        self.assertTrue(close_attempted.wait(1.0))
        self.assertFalse(controller.closed)
        controller.list_release.set()
        client.join(2.0)
        closer.join(2.0)
        self.assertFalse(client.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertNotIn("error", result)
        self.assertEqual(controller.order, ["business_start", "business_end", "close"])
        self.assertTrue(service.closed)

    def test_closing_rejects_new_tasks(self) -> None:
        controller = BlockingCloseController()
        service = WebFaceService(
            self._config(),
            controller_factory=lambda: controller,
            logger=_logger(),
        )
        service.start()
        closer = threading.Thread(target=service.close)
        closer.start()
        self.assertTrue(controller.close_started.wait(1.0))
        with self.assertRaises(NotConfiguredError):
            service.list_identities()
        with self.assertRaises(NotConfiguredError):
            service.call(lambda: 1)
        controller.close_release.set()
        closer.join(2.0)
        self.assertFalse(closer.is_alive())
        self.assertEqual(controller.close_calls, 1)
        self.assertTrue(service.closed)

    def test_check_and_submit_are_atomic_under_close_race(self) -> None:
        controller = RaceController()
        service = WebFaceService(
            self._config(),
            controller_factory=lambda: controller,
            logger=_logger(),
        )
        service.start()
        lock = TrackingLock()
        service._lock = lock
        executor = service._executor
        real_submit = executor.submit
        business_submit_entered = threading.Event()
        allow_business_submit = threading.Event()

        def blocking_submit(function, *args, **kwargs):
            if getattr(function, "__name__", "") == "list_identities":
                business_submit_entered.set()
                allow_business_submit.wait(2.0)
            return real_submit(function, *args, **kwargs)

        executor.submit = blocking_submit
        result: dict[str, object] = {}

        def business() -> None:
            try:
                result["value"] = service.list_identities()
            except Exception as exc:  # noqa: BLE001 - asserted below
                result["error"] = exc

        client = threading.Thread(target=business)
        client.start()
        self.assertTrue(business_submit_entered.wait(1.0))
        close_attempted = threading.Event()

        def do_close() -> None:
            close_attempted.set()
            service.close()

        closer = threading.Thread(target=do_close)
        closer.start()
        self.assertTrue(close_attempted.wait(1.0))
        try:
            # Fixed code holds _lock across submit(), so close() must contend
            # for the lock before it can enqueue controller.close().
            self.assertTrue(lock.contended.wait(1.0))
        finally:
            allow_business_submit.set()
        client.join(2.0)
        closer.join(2.0)
        self.assertFalse(client.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertNotIn("error", result)
        self.assertEqual(controller.order, ["business", "close"])
        self.assertTrue(controller.closed)

    def test_multiple_close_calls_close_controller_once(self) -> None:
        controller = CountingCloseController()
        service = WebFaceService(
            self._config(),
            controller_factory=lambda: controller,
            logger=_logger(),
        )
        service.start()
        barrier = threading.Barrier(8)
        threads: list[threading.Thread] = []

        def do_close() -> None:
            barrier.wait(2.0)
            service.close()

        for _ in range(8):
            thread = threading.Thread(target=do_close)
            threads.append(thread)
            thread.start()
        for thread in threads:
            thread.join(3.0)
            self.assertFalse(thread.is_alive())
        self.assertEqual(controller.close_calls, 1)
        self.assertTrue(service.closed)

    def test_business_call_after_close_is_controlled_error(self) -> None:
        controller = RecordingController()
        service = WebFaceService(
            self._config(),
            controller_factory=lambda: controller,
            logger=_logger(),
        )
        service.start()
        service.close()
        with self.assertRaises(NotConfiguredError):
            service.list_identities()
        with self.assertRaises(NotConfiguredError):
            service.call(lambda: 1)
        self.assertTrue(service.closed)

    def test_initialization_failure_can_close_without_attribute_error(self) -> None:
        service = WebFaceService(None, logger=_logger())
        status = service.start()
        self.assertFalse(status.ready)
        service.close()
        self.assertTrue(service.closed)
        with self.assertRaises(NotConfiguredError):
            service.list_identities()
        with self.assertRaises(NotConfiguredError):
            service.feature_stats()

    def test_real_sqlite_operations_stay_on_service_thread(self) -> None:
        holder: dict[str, object] = {}
        thread_ids: list[int] = []

        class RecordingStore:
            def __init__(self, path):
                thread_ids.append(threading.get_ident())
                self._store = SQLiteFeatureStore(str(path))

            def create_identity(self, name):
                thread_ids.append(threading.get_ident())
                return self._store.create_identity(name)

            def list_identities(self):
                thread_ids.append(threading.get_ident())
                return self._store.list_identities()

            def list_features(self, identity_id):
                thread_ids.append(threading.get_ident())
                return self._store.list_features(identity_id)

            def add_feature(self, *args, **kwargs):
                thread_ids.append(threading.get_ident())
                return self._store.add_feature(*args, **kwargs)

            def close(self):
                thread_ids.append(threading.get_ident())
                self._store.close()

        class FakeRecognizer:
            def __init__(self):
                self.checkpoint_meta = make_meta()

            def extract_from_image(self, path, *, face_selection="single"):
                return make_result(QUERY)

            def close(self):
                pass

        def store_factory(path):
            store = RecordingStore(path)
            holder["store"] = store
            return store

        controller = RecognitionController(
            recognizer_factory=lambda config: FakeRecognizer(),
            store_factory=store_factory,
        )
        service = WebFaceService(
            self._config(),
            controller_factory=lambda: controller,
            logger=_logger(),
        )
        image = self.root / "sample.jpg"
        image.write_bytes(b"fake image")
        try:
            service.start()
            identity_id = service.create_identity("alice")
            service.register_face(identity_id, image)
            identities = service.list_identities()
            stats = service.feature_stats()
        finally:
            service.close()

        self.assertEqual(len(identities), 1)
        self.assertEqual(identities[0].sample_count, 1)
        self.assertEqual(stats["identity_count"], 1)
        self.assertEqual(stats["feature_count"], 1)
        self.assertIn("store", holder)
        self.assertGreaterEqual(len(thread_ids), 6)
        self.assertEqual(len(set(thread_ids)), 1)
        self.assertNotEqual(thread_ids[0], threading.get_ident())


if __name__ == "__main__":
    unittest.main()
