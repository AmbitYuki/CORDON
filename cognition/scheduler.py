from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Any

from cordon.core import Event, Scene

from .profiles import Choice


@dataclass(frozen=True, slots=True)
class Job:
    id: int
    scene: Scene
    event: Event | None
    event_id: int | None
    recipients: tuple[str, ...]
    choice: Choice
    deadline: float
    duration: float
    fault: str = "none"

    @property
    def order(self) -> tuple[float, int, int]:
        return self.deadline, int(self.event is None), self.id


@dataclass(slots=True)
class Work:
    job: Job
    remaining: float
    expected: float
    started: float | None = None


class EarliestDeadlineFirst:
    """Preemptible deliberative jobs, continuous slot refill, and a deterministic tie break."""

    def __init__(self, slots: int, record: Callable[..., Any] | None = None):
        if type(slots) is not int or slots < 1:
            raise ValueError("the scheduler needs at least one slot")
        self.slots = slots
        self.time = 0.0
        self._running: dict[int, Work] = {}
        self._waiting: list[tuple[tuple[float, int, int], Work]] = []
        self._record = record
        self._live: set[int] = set()

    def _start(self, work: Work) -> None:
        if work.started is not None and self._record is not None:
            self._record("resume", self.time, job_id=work.job.id)
        work.started = self.time
        self._running[work.job.id] = work

    def _pause(self, work: Work) -> None:
        assert work.started is not None
        used = self.time - work.started
        work.remaining -= used
        work.expected = max(0.0, work.expected - used)
        self._running.pop(work.job.id)
        heapq.heappush(self._waiting, (work.job.order, work))
        if self._record is not None:
            self._record("preempt", self.time, job_id=work.job.id, remaining=work.remaining)

    def submit(self, job: Job, *, retry: bool = False) -> None:
        if (
            not all(map(isfinite, (job.duration, job.scene.time, job.deadline)))
            or job.duration <= 0
            or job.scene.time > self.time + 1e-8
            or (not retry and self.time - job.scene.time > 1e-8)
        ):
            raise ValueError("job must arrive now and have positive duration")
        if job.id in self._live:
            raise ValueError(f"job {job.id} is already queued")
        self._live.add(job.id)
        work = Work(job, job.duration, job.choice.median)
        if len(self._running) == self.slots and job.choice.endpoint != "deliberative":
            victim = max(
                (w for w in self._running.values() if w.job.choice.endpoint == "deliberative"),
                key=lambda w: w.job.order,
                default=None,
            )
            if victim:
                self._pause(victim)
                self._start(work)
                return
        if len(self._running) < self.slots:
            self._start(work)
        else:
            heapq.heappush(self._waiting, (job.order, work))

    def waiting_time(self, deadline: float, reflex: bool = True) -> float:
        if len(self._running) < self.slots or (
            reflex and any(w.job.choice.endpoint == "deliberative" for w in self._running.values())
        ):
            return 0.0
        finish = []
        for w in self._running.values():
            assert w.started is not None
            finish.append(max(0.0, w.expected + w.started - self.time))
        heapq.heapify(finish)
        for order, w in sorted(self._waiting, key=lambda item: item[0]):
            if order[0] > deadline:
                break
            heapq.heapreplace(finish, finish[0] + w.expected)
        return finish[0]

    def advance(self, now: float) -> list[tuple[float, Job]]:
        if not isfinite(now) or now < self.time - 1e-10:
            raise ValueError("scheduler time cannot run backwards")
        completed = []
        while self._running:
            end, key = min((w.started + w.remaining, i) for i, w in self._running.items())
            if end > now + 1e-10:
                break
            self.time = end
            completed.append((end, self._running.pop(key).job))
            self._live.remove(key)
            if self._waiting:
                self._start(heapq.heappop(self._waiting)[1])
        self.time = now
        return completed
