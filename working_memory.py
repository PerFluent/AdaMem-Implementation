from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict, List

from .schemas import NormalizedTurn, WorkingMemoryItem


class InMemoryWorkingMemory:
    """Per-participant FIFO working memory."""

    def __init__(self, capacity_per_participant: int = 20, consolidation_size: int = 5):
        if capacity_per_participant <= 0:
            raise ValueError("capacity_per_participant must be positive")
        if consolidation_size <= 0:
            raise ValueError("consolidation_size must be positive")
        if consolidation_size > capacity_per_participant:
            raise ValueError("consolidation_size must be <= capacity_per_participant")

        self.capacity_per_participant = capacity_per_participant
        self.consolidation_size = consolidation_size
        self._buffers: Dict[str, Deque[WorkingMemoryItem]] = defaultdict(deque)

    def append(self, turn: NormalizedTurn) -> None:
        buffer = self._buffers[turn.participant_id]
        buffer.append(turn.to_working_item())
        while len(buffer) > self.capacity_per_participant:
            buffer.popleft()

    def get_recent(self, participant_id: str, limit: int = 5) -> List[WorkingMemoryItem]:
        if limit <= 0:
            return []
        return list(self._buffers.get(participant_id, deque()))[-limit:]

    def should_consolidate(self, participant_id: str) -> bool:
        return len(self._buffers.get(participant_id, deque())) >= self.consolidation_size

    def pop_oldest_segment(self, participant_id: str) -> List[WorkingMemoryItem]:
        buffer = self._buffers.get(participant_id, deque())
        segment: List[WorkingMemoryItem] = []
        while buffer and len(segment) < self.consolidation_size:
            segment.append(buffer.popleft())
        return segment

    def snapshot(self) -> Dict[str, List[WorkingMemoryItem]]:
        return {participant_id: list(items) for participant_id, items in self._buffers.items()}
