"""verl tools for the per-episode memory store (plan M2.2).

Mirrors quarl/tool/search_tool.py, but talks to memory_server.py instead of the
wiki retriever, and is namespaced by episode_id.

Two tools:
  MemoryWriteTool  (writer phase only)  - memory_write(entries)
  MemorySearchTool (solver phase only)  - memory_search(query_list)

Phase availability is switched via the tool-config yaml (memory_write_tool_config.yaml
vs memory_search_tool_config.yaml) — the writer never gets a search tool and the
solver never gets a write tool.

episode_id is bound at instance creation from the dataset row's tools_kwargs
(create_kwargs: {episode_id: ...}); it is never model-controlled, so a trajectory
cannot read or write another episode's memory.
"""

import asyncio
import json
import logging
import os
import re
from typing import Any, Optional, Tuple
from uuid import uuid4

import requests

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class _MemoryToolBase(BaseTool):
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instance_dict = {}
        self.memory_service_url = config.get("memory_service_url")
        assert self.memory_service_url, "Configuration must include 'memory_service_url'"
        self.timeout = config.get("timeout", 30)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())
        episode_id = kwargs.get("episode_id")
        self._instance_dict[instance_id] = {"episode_id": episode_id, "response": "", "reward": []}
        return instance_id, ToolResponse()

    def _post(self, endpoint: str, payload: dict) -> dict:
        url = f"{self.memory_service_url.rstrip('/')}/{endpoint}"
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _episode_id(self, instance_id: str) -> Optional[str]:
        return self._instance_dict.get(instance_id, {}).get("episode_id")

    async def calc_reward(self, instance_id: str, **kwargs):
        return self._instance_dict[instance_id]["reward"]

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)


class MemoryWriteTool(_MemoryToolBase):
    """Writer-phase tool: append entries to the episode's memory store.

    Tool parameters (model-generated):
        entries: list[str]                       - plain adds (stage 1)
                 or list[{op, id?, text?}]       - add/update/delete ops (stage 2)
    """

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> Tuple[ToolResponse, float, dict]:
        entries = parameters.get("entries")
        if not entries or not isinstance(entries, list):
            msg = "Error: 'entries' is missing, empty, or not a list."
            return ToolResponse(text=json.dumps({"result": msg})), 0.0, {}

        episode_id = self._episode_id(instance_id)
        if not episode_id:
            return ToolResponse(text=json.dumps({"result": "Error: no episode_id bound to this trajectory."})), 0.0, {}

        try:
            result = await asyncio.to_thread(self._post, "write", {"episode_id": episode_id, "entries": entries})
            if result.get("ok"):
                text = json.dumps({
                    "result": "written",
                    "n_entries": result["n_entries"],
                    "total_tokens": result["total_tokens"],
                    "budget_tokens": result["budget_tokens"],
                })
            else:
                text = json.dumps({"result": f"write rejected: {result.get('error')}", **{
                    k: result[k] for k in ("budget_tokens", "would_be_tokens", "current_tokens") if k in result}})
            metrics = {"ok": bool(result.get("ok")), "total_tokens": result.get("total_tokens", 0)}
            return ToolResponse(text=text), 0.0, metrics
        except Exception as e:
            logger.error(f"[MemoryWriteTool] Execution failed: {e}")
            return ToolResponse(text=json.dumps({"result": f"memory write failed: {e}"})), 0.0, {"error": str(e)}


class MemorySearchTool(_MemoryToolBase):
    """Solver-phase tool: BM25 search over the episode's committed memory."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.topk = config.get("topk", 3)
        self.backend = config.get("backend", "bm25")
        self._stopwords = {"a", "an", "and", "or", "the", "when", "where", "what", "who"}

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> Tuple[ToolResponse, float, dict]:
        query_list = parameters.get("query_list")
        if not query_list or not isinstance(query_list, list):
            msg = "Error: 'query_list' is missing, empty, or not a list."
            return ToolResponse(text=json.dumps({"result": msg})), 0.0, {}

        cleaned, seen, invalid = [], set(), 0
        for query in query_list:
            query = str(query).strip()
            content = [
                token.lower() for token in re.findall(r"\w+", query)
                if token.lower() not in self._stopwords
            ]
            if not content or query.lower() in seen:
                invalid += 1
                continue
            seen.add(query.lower())
            cleaned.append(query)
        if not cleaned:
            text = json.dumps({"result": "invalid search query; use people plus event keywords"})
            return ToolResponse(text=text), -0.1, {
                "query_count": len(query_list), "valid_queries": 0,
                "invalid_queries": invalid, "total_results": 0,
            }

        episode_id = self._episode_id(instance_id)
        if not episode_id:
            return ToolResponse(text=json.dumps({"result": "Error: no episode_id bound to this trajectory."})), 0.0, {}

        try:
            result = await asyncio.to_thread(
                self._post, "search", {"episode_id": episode_id, "queries": cleaned,
                                       "topk": self.topk, "backend": self.backend}
            )
            hits = result.get("result", [])
            returned = []
            seen_ids = set()
            for q, docs in zip(cleaned, hits):
                for d in docs:
                    entry_id = d.get("id")
                    if entry_id in seen_ids:
                        continue
                    seen_ids.add(entry_id)
                    returned.append({
                        "id": entry_id,
                        "fact": d.get("fact", d.get("contents", d.get("text", ""))),
                        "timestamps": d.get("timestamps", []),
                        "history": [
                            {
                                "fact": h.get("fact", ""),
                                "status": h.get("status", "superseded"),
                                "timestamps": [s.get("timestamp", "unknown")
                                               for s in h.get("source_sessions", [])],
                            }
                            for h in d.get("history", [])
                        ],
                    })
            text = json.dumps({"result": returned or "no results"}, ensure_ascii=False)
            self._instance_dict[instance_id]["reward"].append(text.strip())
            return ToolResponse(text=text), 0.0, {
                "query_count": len(query_list), "valid_queries": len(cleaned),
                "invalid_queries": invalid, "total_results": sum(len(d) for d in hits),
            }
        except Exception as e:
            logger.error(f"[MemorySearchTool] Execution failed: {e}")
            return ToolResponse(text=json.dumps({"result": f"memory search failed: {e}"})), 0.0, {"error": str(e)}
