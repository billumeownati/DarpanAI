"""The ``Stage`` protocol and a minimal sequential ``Pipeline``.

A stage is a versioned, typed transformation ``In -> Out``. Stages are composed into a
pipeline; the runner records per-stage wall-clock timings. Later phases extend this into a
DAG with content-hash caching without changing the stage contract.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class StageContext:
    """Mutable run-wide state shared with every stage."""

    timings_ms: dict[str, float] = field(default_factory=dict)
    model_ids: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class Stage[In, Out](Protocol):
    """One pipeline step. ``name`` must be unique within a pipeline."""

    name: str
    version: str

    def run(self, inp: In, ctx: StageContext) -> Out: ...


class Pipeline:
    """Runs stages in order, feeding each stage's output to the next."""

    def __init__(self, stages: list[Stage[Any, Any]]) -> None:
        names = [s.name for s in stages]
        if len(set(names)) != len(names):
            msg = f"duplicate stage names: {names}"
            raise ValueError(msg)
        self.stages = stages

    def run(self, inp: Any, ctx: StageContext | None = None) -> tuple[Any, StageContext]:
        ctx = ctx or StageContext()
        value = inp
        for stage in self.stages:
            start = time.perf_counter()
            value = stage.run(value, ctx)
            ctx.timings_ms[stage.name] = (time.perf_counter() - start) * 1000.0
        return value, ctx
