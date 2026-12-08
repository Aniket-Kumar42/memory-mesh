"""HTTP client for talking to the MemoryMesh FastAPI backend."""

from __future__ import annotations

from typing import Any

import requests

from utils.config import get_settings


class MemoryMeshClient:
    def __init__(self, base_url: str | None = None, timeout: float = 15.0) -> None:
        self.base_url = (base_url or get_settings().api_base_url).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        resp = requests.request(method, url, timeout=self.timeout, **kwargs)
        if not resp.ok:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"API {resp.status_code}: {detail}")
        return resp.json()

    def health(self) -> dict:
        return self._request("GET", "/health")

    def ingest(self, payload: dict) -> dict:
        return self._request("POST", "/memories/ingest", json=payload)

    def query(self, payload: dict) -> dict:
        return self._request("POST", "/memories/query", json=payload)

    def list_memories(self, status: str | None = None, context_env: str | None = None) -> list[dict]:
        params = {}
        if status and status != "all":
            params["status"] = status
        if context_env and context_env != "all":
            params["context_env"] = context_env
        return self._request("GET", "/memories", params=params)

    def resolve_memory(
        self, memory_id: int, new_status: str, resolution_note: str, supersede_memory_id: int | None = None
    ) -> dict:
        return self._request(
            "POST",
            f"/memories/{memory_id}/resolve",
            json={
                "new_status": new_status,
                "resolution_note": resolution_note,
                "supersede_memory_id": supersede_memory_id,
            },
        )

    def get_graph(self) -> dict:
        return self._request("GET", "/graph")

    def get_conflicts(self) -> dict:
        return self._request("GET", "/conflicts")

    def get_audit(self, limit: int = 100) -> list[dict]:
        return self._request("GET", "/audit", params={"limit": limit})

    def run_demo(self, reset_first: bool = True) -> dict:
        return self._request("POST", "/demo/run", params={"reset_first": reset_first})

    def reset_demo(self) -> dict:
        return self._request("POST", "/demo/reset")
