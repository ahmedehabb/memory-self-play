"""Demand-driven prefix refresh (2026-10-15).

Measured on train_20261014_ms22_m3_v41_budget040: the on-policy prefix refresh
rebuilt every state of every training stream (26 streams, 486 states, chains up
to 32 writes) every ``max_age_steps`` = 5 steps, ~20 min each, while the 5 x 8
episodes of one window read only 31-32 states on 20-23 streams and never a
chain deeper than 21-22 writes. The trainer now peeks the endpoints of the next
``max_age_steps`` batches with a shadow of its own dataloader, derives the
(stream, position) states those episodes will read and builds only those
chains, each up to its deepest needed position. Freshness is unchanged: every
consumed state was written by the policy of the last refresh.
"""
from __future__ import annotations

from collections import deque
from itertools import islice
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


def _default_extras(batch: dict) -> List[dict]:
    return [dict(row) for row in batch["extra_info"]]


class EndpointPrefetch:
    """Looks ahead on a shadow of the trainer's training dataloader.

    ``make_loader`` builds a loader with the same dataset, sampler construction
    (seed), batch size and ``drop_last`` as the trainer's, so both yield the same
    endpoint rows in the same order; ``total_epochs`` chains the epochs the way
    the fit loop does. ``advance()`` is called once per batch the real loader
    yields and returns the shadow's copy of that batch's ``extra_info`` rows;
    ``peek(n)`` returns the rows of the ``n`` batches after it. The shadow never
    touches the real loader, so checkpoints and resumes see the real position.
    """

    def __init__(
        self,
        make_loader: Callable[[], Iterable],
        total_epochs: int,
        lookahead: int,
        extras_of: Callable[[dict], List[dict]] = _default_extras,
    ) -> None:
        if lookahead < 1:
            raise ValueError("EndpointPrefetch lookahead must be >= 1")
        self._loader = make_loader()
        self._total_epochs = max(1, int(total_epochs))
        self._lookahead = int(lookahead)
        self._extras_of = extras_of
        self._batches: Iterator[List[dict]] = self._iterate()
        self._queue: deque = deque()
        self._exhausted = False
        self.current: Optional[List[dict]] = None
        self.position = 0  # batches handed out by advance()

    def _iterate(self) -> Iterator[List[dict]]:
        for _epoch in range(self._total_epochs):
            for batch in self._loader:
                yield self._extras_of(batch)

    def _fill(self) -> None:
        while not self._exhausted and len(self._queue) < self._lookahead:
            try:
                self._queue.append(next(self._batches))
            except StopIteration:
                self._exhausted = True

    def advance(self) -> Optional[List[dict]]:
        """The next batch of the shadow (the one the real loader yields now)."""
        self._fill()
        if not self._queue:
            self.current = None
            return None
        self.current = self._queue.popleft()
        self.position += 1
        self._fill()
        return self.current

    def peek(self, n: int) -> List[List[dict]]:
        """The ``n`` batches after the current one (fewer at the end of training)."""
        if n <= 0:
            return []
        if n > self._lookahead:
            self._lookahead = int(n)
        self._fill()
        return [list(batch) for batch in islice(self._queue, n)]

    def skip(self, n_batches: int) -> int:
        """Consume ``n_batches`` (a resumed run's already-trained batches)."""
        skipped = 0
        for _ in range(max(0, int(n_batches))):
            if self.advance() is None:
                break
            skipped += 1
        return skipped


def endpoint_keys(extras: Sequence[dict]) -> List[Tuple[str, int]]:
    """(stream, k) of every endpoint row, for comparing a shadow batch with the real one."""
    return [(str(row["stream_id"]), int(row["k"])) for row in extras]


def episode_prefix_positions(
    extras: Sequence[dict], horizons: Sequence[int]
) -> List[Tuple[str, int]]:
    """The cached prefix state each episode reads: (stream, start - 1) when start > 0.

    Mirrors ``_plan_multisession_episode``: a horizon ``h >= 1`` ending at
    session ``k`` starts at ``max(0, k - h + 1)`` on the state after sessions
    ``0..start-1``; horizon 0 and episodes starting at session 0 read nothing.
    """
    if len(extras) != len(horizons):
        raise ValueError("one horizon is required per endpoint")
    positions: List[Tuple[str, int]] = []
    for endpoint, horizon in zip(extras, horizons):
        end = int(endpoint["k"])
        horizon = int(horizon)
        start = 0 if horizon <= 0 else max(0, end - horizon + 1)
        if start > 0:
            positions.append((str(endpoint["stream_id"]), start - 1))
    return positions


def chain_depths(positions: Iterable[Tuple[str, int]]) -> Dict[str, int]:
    """Deepest needed position per stream: the chain to write (sessions 0..depth)."""
    depths: Dict[str, int] = {}
    for stream_id, position in positions:
        if position > depths.get(stream_id, -1):
            depths[stream_id] = int(position)
    return depths
