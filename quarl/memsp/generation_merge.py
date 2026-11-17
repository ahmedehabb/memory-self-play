"""Merge the generation calls of pipelines that do not depend on each other (2026-11-17).

One training step ran the question pipeline (proposer generation, compose call, every gate: ~860 s, ~30
calls) and then the writer chain (8 rounds of 32 actions, 32-86 s each: ~610 s). Neither reads the
other's output -- the proposer sees raw sessions, the writer its own memory chain -- and every call is
latency-bound: it waits for its slowest row while the engine has room. Here each pipeline runs in its own
thread and calls :meth:`GenerationMerger.submit` where it used to call the engine. When EVERY live
pipeline is waiting in ``submit`` the pending requests go out as ONE engine call and each caller gets its
own rows back. A multi-step pipeline (the writer: round t+1 needs round t's memories) simply submits
again; a pipeline that finishes leaves the barrier, so the other continues alone.

The merger knows nothing about batches: ``dispatch(requests) -> results`` (same order, same length) is
injected by the trainer, which owns concatenation, per-row sampling and the split.
"""
import threading
from typing import Any, Callable, List, Optional, Sequence


class GenerationMerger:
    def __init__(self, dispatch: Callable[[List[Any]], Sequence[Any]], pipelines: int):
        if pipelines < 1:
            raise ValueError("at least one pipeline")
        self._dispatch = dispatch
        self._live = int(pipelines)
        self._cond = threading.Condition()
        self._pending: List[dict] = []
        self._dispatching = False
        self._error: Optional[BaseException] = None
        self.calls = 0
        self.merged_calls = 0
        self.requests = 0

    def submit(self, request: Any) -> Any:
        """Block until this request has been generated (alone or merged); returns its result."""
        slot = {"request": request, "done": False, "result": None, "error": None}
        with self._cond:
            self._pending.append(slot)
            self.requests += 1
            while not slot["done"]:
                if self._error is not None:
                    if slot in self._pending:
                        self._pending.remove(slot)
                    raise RuntimeError("another pipeline of this merged phase failed") from self._error
                if not self._dispatching and self._pending and len(self._pending) >= self._live:
                    batch, self._pending = self._pending, []
                    self._dispatching = True
                    self._cond.release()
                    try:
                        try:
                            results = list(self._dispatch([item["request"] for item in batch]))
                            if len(results) != len(batch):
                                raise RuntimeError(
                                    f"merged dispatch returned {len(results)} results for {len(batch)} requests"
                                )
                            for item, result in zip(batch, results):
                                item["result"] = result
                        except BaseException as error:  # delivered to every waiting caller
                            for item in batch:
                                item["error"] = error
                    finally:
                        self._cond.acquire()
                        self._dispatching = False
                        self.calls += 1
                        self.merged_calls += int(len(batch) > 1)
                        for item in batch:
                            item["done"] = True
                        self._cond.notify_all()
                else:
                    self._cond.wait()
        if slot["error"] is not None:
            raise slot["error"]
        return slot["result"]

    def leave(self, error: Optional[BaseException] = None) -> None:
        """A pipeline finished (or failed): it no longer takes part in the barrier."""
        with self._cond:
            self._live = max(0, self._live - 1)
            if error is not None and self._error is None:
                self._error = error
            self._cond.notify_all()


def run_merged(merger: GenerationMerger, pipelines: Sequence[Callable[[], Any]]) -> List[Any]:
    """Run ``pipelines`` (zero-argument callables) in threads over one merger; returns their results in order.

    The first failure is re-raised in the caller after every thread has stopped; a failed pipeline releases
    the others (their pending ``submit`` raises) so no thread is left waiting.
    """
    results: List[Any] = [None] * len(pipelines)
    errors: List[Optional[BaseException]] = [None] * len(pipelines)

    def work(index: int) -> None:
        try:
            results[index] = pipelines[index]()
        except BaseException as error:
            errors[index] = error
            merger.leave(error)
        else:
            merger.leave()

    threads = [threading.Thread(target=work, args=(i,), name=f"memsp-merged-{i}", daemon=True)
               for i in range(len(pipelines))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    primary = [e for e in errors if e is not None and "another pipeline of this merged phase failed" not in str(e)]
    if primary or any(e is not None for e in errors):
        raise (primary or [e for e in errors if e is not None])[0]
    return results
