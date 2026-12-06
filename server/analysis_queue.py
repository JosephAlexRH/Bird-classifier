"""Bounded analysis queue for the hub (plan A5).

Every image is saved before it is queued, so the queue only decides which frames
get analysed. When the classifier falls behind (a burst storm, a slow model) it
skips the oldest frames instead of drifting further behind the cameras:

- more than ``max_depth`` frames still waiting: the oldest waiting frame is marked
  ``analysis_backlog`` and will be skipped when it comes up;
- a frame that waited longer than ``max_lag_seconds`` is skipped the same way.

Skipped frames still come out of ``get`` in arrival order, so visits and counts
see every frame; only the models are not run on them. ``0`` turns either bound off.

``get`` returns ``(path, skip_reason, waited_seconds)``; ``skip_reason`` is ``None``
for a frame to analyse. ``task_done``, ``join`` and ``unfinished_tasks`` behave as
in :class:`queue.Queue`.
"""
from __future__ import annotations

import queue
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

SKIP_DEPTH = "analysis_backlog_depth"
SKIP_LAG = "analysis_backlog_lag"


class AnalysisQueue(queue.Queue):
    def __init__(self, max_depth: int = 60, max_lag_seconds: float = 300.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if max_depth < 0 or max_lag_seconds < 0:
            raise ValueError("max_depth and max_lag_seconds must be zero (off) or positive")
        self.max_depth = int(max_depth)
        self.max_lag_seconds = float(max_lag_seconds)
        self.clock = clock
        self.skipped = 0
        self.analysed = 0
        self.last_wait_seconds: float | None = None
        super().__init__()

    # queue.Queue calls these with self.mutex held.
    def _init(self, maxsize: int) -> None:
        self.queue: deque = deque()

    def _put(self, item: Path) -> None:
        self.queue.append([item, self.clock(), None])
        if self.max_depth:
            waiting = [entry for entry in self.queue if entry[2] is None]
            for entry in waiting[:max(0, len(waiting) - self.max_depth)]:
                entry[2] = SKIP_DEPTH

    def _get(self) -> tuple[Path, str | None, float]:
        path, enqueued, reason = self.queue.popleft()
        waited = max(0.0, self.clock() - enqueued)
        if reason is None and self.max_lag_seconds and waited > self.max_lag_seconds:
            reason = SKIP_LAG
        if reason is None:
            self.analysed += 1
            self.last_wait_seconds = waited
        else:
            self.skipped += 1
        return path, reason, waited

    def stats(self) -> dict[str, Any]:
        with self.mutex:
            now = self.clock()
            waiting = [entry for entry in self.queue if entry[2] is None]
            return {
                "depth": len(self.queue),
                "waiting_for_analysis": len(waiting),
                "marked_skip": len(self.queue) - len(waiting),
                "oldest_wait_seconds": round(now - self.queue[0][1], 1) if self.queue else 0.0,
                "last_analysis_lag_seconds": (round(self.last_wait_seconds, 1)
                                              if self.last_wait_seconds is not None else None),
                "analysed": self.analysed,
                "skipped_backlog": self.skipped,
                "max_depth": self.max_depth,
                "max_lag_seconds": self.max_lag_seconds,
            }
