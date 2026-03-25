from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Thread
from typing import Any, Dict, List, Optional, Set

from .schemas import GraphMemoryUpdate


def _run_coro_sync(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: Dict[str, Any] = {}
    error: Dict[str, BaseException] = {}

    def _runner():
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            error["value"] = exc

    thread = Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "value" in error:
        raise error["value"]
    return result.get("value")


@dataclass(slots=True)
class GraphitiConfig:
    uri: str
    user: str
    password: str
    group_id: str = "default"
    enabled: bool = True


class GraphitiMemoryBackend:
    """Optional Graphiti adapter for graph memory persistence and retrieval.

    Graphiti is async-first, so this adapter provides sync wrappers suitable for
    the current adadem orchestration layer.
    """

    def __init__(self, config: GraphitiConfig):
        self.config = config
        self._graphiti = None
        self._episode_type_json = None

    @property
    def available(self) -> bool:
        return self.config.enabled and self._graphiti is not None and self._episode_type_json is not None

    def initialize(self) -> None:
        if not self.config.enabled:
            return
        try:
            from graphiti_core import Graphiti
            from graphiti_core.nodes import EpisodeType
        except ImportError:
            return

        self._graphiti = Graphiti(self.config.uri, self.config.user, self.config.password)
        self._episode_type_json = EpisodeType.json
        _run_coro_sync(self._graphiti.build_indices_and_constraints())

    def add_graph_update(self, graph_update: GraphMemoryUpdate) -> Optional[Dict[str, Any]]:
        if not self.available:
            return None

        payload = {
            "participant_id": graph_update.participant_id,
            "episode_id": graph_update.episode_id,
            "nodes": graph_update.nodes,
            "edges": graph_update.edges,
            "provenance": graph_update.provenance,
        }

        return _run_coro_sync(
            self._graphiti.add_episode(
                name=f"adadem_graph_update:{graph_update.episode_id}",
                episode_body=json.dumps(payload, ensure_ascii=True),
                source=self._episode_type_json,
                source_description="AdaMem graph memory update",
                reference_time=datetime.now(timezone.utc),
                group_id=self.config.group_id,
            )
        )

    def search(
        self,
        query: str,
        *,
        center_node_uuid: Optional[str] = None,
        limit: int = 10,
        hops: int = 1,
    ) -> List[Dict[str, Any]]:
        if not self.available:
            return []

        seeds = self._search_once(query, center_node_uuid=center_node_uuid, limit=limit)
        if hops <= 1:
            return seeds

        collected: List[Dict[str, Any]] = []
        seen_uuids: Set[str] = set()
        frontier = seeds
        for item in frontier:
            collected.append(item)
            if item.get("uuid"):
                seen_uuids.add(str(item["uuid"]))

        for hop in range(2, hops + 1):
            next_frontier: List[Dict[str, Any]] = []
            center_nodes = self._frontier_node_ids(frontier)
            if not center_nodes:
                break
            per_node_limit = max(2, limit // max(len(center_nodes), 1))
            for node_uuid in center_nodes:
                for relation in self._search_once(query, center_node_uuid=node_uuid, limit=per_node_limit):
                    relation["hop_distance"] = hop
                    relation["center_node_uuid"] = node_uuid
                    relation_uuid = str(relation.get("uuid") or "")
                    if relation_uuid and relation_uuid in seen_uuids:
                        continue
                    if relation_uuid:
                        seen_uuids.add(relation_uuid)
                    next_frontier.append(relation)
            if not next_frontier:
                break
            collected.extend(next_frontier)
            frontier = next_frontier

        return collected

    def _search_once(self, query: str, *, center_node_uuid: Optional[str], limit: int) -> List[Dict[str, Any]]:
        results = _run_coro_sync(
            self._graphiti.search(
                query,
                center_node_uuid=center_node_uuid,
                num_results=limit,
                group_ids=[self.config.group_id],
            )
        )

        formatted: List[Dict[str, Any]] = []
        for item in results or []:
            formatted.append(
                {
                    "uuid": getattr(item, "uuid", None),
                    "fact": getattr(item, "fact", None),
                    "relationship": getattr(item, "relationship", None),
                    "source": getattr(item, "source", None),
                    "target": getattr(item, "target", None),
                    "source_node_uuid": getattr(item, "source_node_uuid", None),
                    "target_node_uuid": getattr(item, "target_node_uuid", None),
                    "valid_at": getattr(item, "valid_at", None),
                    "invalid_at": getattr(item, "invalid_at", None),
                    "hop_distance": 1,
                }
            )
        return formatted

    def _frontier_node_ids(self, frontier: List[Dict[str, Any]]) -> List[str]:
        node_ids: List[str] = []
        seen = set()
        for relation in frontier:
            for key in ("source_node_uuid", "target_node_uuid"):
                value = str(relation.get(key) or "").strip()
                if not value or value in seen:
                    continue
                seen.add(value)
                node_ids.append(value)
        return node_ids

    def close(self) -> None:
        if not self.available:
            return
        _run_coro_sync(self._graphiti.close())
