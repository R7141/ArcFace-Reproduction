"""Single persistent background worker for GUI business calls (Stage C5-R1).

All calls that touch ``RecognitionController`` (model loading, inference,
SQLite reads/writes, close) are submitted here and execute on one non-daemon
thread, serially.  The worker never touches Tk; the GUI polls ``poll()`` on the
Tk main thread and updates widgets there.
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable

__all__ = ["BackgroundWorker", "WorkerEvent"]


@dataclass(frozen=True)
class WorkerEvent:
    """Result delivered from the worker thread to the Tk main thread."""

    kind: str  # "success" | "error" | "closed"
    task_id: int | None
    result: Any = None
    error: BaseException | None = None


@dataclass(frozen=True)
class _Task:
    task_id: int
    description: str
    work: Callable[[], Any]
    kind: str = "task"


class BackgroundWorker:
    """One persistent, serial, non-daemon worker thread."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger(__name__)
        self._tasks: queue.Queue[_Task] = queue.Queue()
        self._events: queue.Queue[WorkerEvent] = queue.Queue()
        self._next_id = 0
        self._closing = False
        self._closed = False
        self._started = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="gui-worker", daemon=False
        )
        self._thread.start()

    @property
    def started(self) -> bool:
        return self._started.is_set()

    def wait_started(self, timeout: float = 1.0) -> bool:
        return self._started.wait(timeout)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def closing(self) -> bool:
        return self._closing

    @property
    def thread_ident(self) -> int | None:
        return self._thread.ident

    def submit(self, description: str, work: Callable[[], Any]) -> int | None:
        """Queue a business task; return ``None`` if the worker is closing."""

        if self._closing or self._closed or not self._thread.is_alive():
            return None
        task_id = self._next_id
        self._next_id += 1
        self._tasks.put(_Task(task_id=task_id, description=description, work=work))
        return task_id

    def request_close(self, close_work: Callable[[], Any]) -> bool:
        """Queue controller close after all already-queued tasks."""

        if self._closing or self._closed:
            return False
        if not self._thread.is_alive():
            self._closed = True
            return False
        self._closing = True
        self._tasks.put(
            _Task(task_id=-1, description="close", work=close_work, kind="close")
        )
        return True

    def poll(self) -> list[WorkerEvent]:
        """Return all currently available events (call from Tk main thread)."""

        events: list[WorkerEvent] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return events

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout=timeout)

    def _run(self) -> None:
        self._started.set()
        while True:
            task = self._tasks.get()
            if task.kind == "close":
                error: BaseException | None = None
                try:
                    task.work()
                except Exception as exc:  # noqa: BLE001 - reported to GUI
                    error = exc
                    self._logger.exception("background worker close failed")
                self._closed = True
                self._events.put(WorkerEvent(kind="closed", task_id=None, error=error))
                return
            try:
                result = task.work()
            except Exception as exc:  # noqa: BLE001 - reported to GUI
                self._logger.exception(
                    "background task failed: %s", task.description
                )
                self._events.put(
                    WorkerEvent(kind="error", task_id=task.task_id, error=exc)
                )
            else:
                self._events.put(
                    WorkerEvent(kind="success", task_id=task.task_id, result=result)
                )
