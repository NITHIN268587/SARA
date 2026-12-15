from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from sara.infra.vector_store import (
    EPISODIC_COLLECTION,
    SEMANTIC_COLLECTION,
    VectorMemoryStore,
)
from sara.llm.router import HybridModelRouter


class MemoryConsolidation(BaseModel):
    """Structured memory lesson extracted after an agent run completes."""

    episodic_summary: str
    semantic_facts: list[str] = Field(default_factory=list)
    outcome: str = "completed"


class MemoryManager:
    """Coordinates semantic (long-term) and episodic memory recall & consolidation."""

    def __init__(self, vectors: VectorMemoryStore, router: HybridModelRouter) -> None:
        self.vectors = vectors
        self.router = router
        self.vectors.ensure_collections()

    def remember_semantic(
        self,
        workspace_id: str,
        content: str,
        kind: str = "fact",
        source_run_id: str | None = None,
    ) -> str:
        """Persist a durable semantic fact or user preference in Qdrant."""
        return self.vectors.upsert_memory(
            SEMANTIC_COLLECTION,
            content=content,
            metadata={
                "workspace_id": workspace_id,
                "kind": kind,
                "source_run_id": source_run_id,
            },
        )

    def recall_for_goal(
        self,
        workspace_id: str,
        goal: str,
        limit: int = 3,
    ) -> dict[str, list[dict[str, Any]]]:
        """Retrieve relevant semantic and episodic memories scoped to workspace_id."""
        semantic_hits = [
            hit
            for hit in self.vectors.search_memory(SEMANTIC_COLLECTION, goal, limit=limit * 2)
            if hit.get("payload", {}).get("workspace_id") == workspace_id
        ][:limit]
        episodic_hits = [
            hit
            for hit in self.vectors.search_memory(EPISODIC_COLLECTION, goal, limit=limit * 2)
            if hit.get("payload", {}).get("workspace_id") == workspace_id
        ][:limit]
        return {"semantic": semantic_hits, "episodic": episodic_hits}

    async def consolidate_run(
        self,
        workspace_id: str,
        run_id: str,
        goal: str,
        status: str,
        tasks: list[dict[str, Any]],
        verdict: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Extract episodic trajectory and durable facts after a run finishes."""
        llm_result = await self.router.ainvoke_structured(
            "memory",
            MemoryConsolidation,
            [
                SystemMessage(
                    content=(
                        "You are SARA's Memory Manager. Summarize what worked or failed in this "
                        "run as an episodic lesson and extract durable semantic facts."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        {
                            "goal": goal,
                            "status": status,
                            "tasks": [
                                {"key": t["node_key"], "agent": t["assigned_agent"], "status": t["status"]}
                                for t in tasks
                            ],
                            "verdict": verdict,
                        }
                    )
                ),
            ],
        )

        lesson: MemoryConsolidation = llm_result.output
        if lesson.episodic_summary.startswith("mock_"):
            agents_used = " -> ".join(t["assigned_agent"] for t in tasks) or "none"
            lesson = MemoryConsolidation(
                episodic_summary=(
                    f"Goal '{goal[:80]}' ended with status={status} via [{agents_used}]. "
                    f"Verifier feedback: {(verdict or {}).get('feedback', 'n/a')}"
                ),
                semantic_facts=[
                    f"Task pattern '{goal[:60]}' succeeded using workflow [{agents_used}]."
                ]
                if status == "completed"
                else [],
                outcome=status,
            )

        episodic_id = self.vectors.upsert_memory(
            EPISODIC_COLLECTION,
            content=lesson.episodic_summary,
            metadata={
                "workspace_id": workspace_id,
                "run_id": run_id,
                "outcome": lesson.outcome,
                "kind": "episode",
            },
        )
        semantic_ids = [
            self.remember_semantic(
                workspace_id=workspace_id,
                content=fact,
                kind="learned_pattern",
                source_run_id=run_id,
            )
            for fact in lesson.semantic_facts
        ]
        return {
            "episodic_id": episodic_id,
            "semantic_ids": semantic_ids,
            "episodic_summary": lesson.episodic_summary,
            "telemetry": llm_result.telemetry.model_dump(),
        }

    def list_memories(
        self,
        collection_name: str,
        workspace_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Browse stored memories from Qdrant for inspection."""
        points, _ = self.vectors.client.scroll(
            collection_name=collection_name,
            limit=limit,
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for point in points:
            payload = point.payload or {}
            if workspace_id is not None and payload.get("workspace_id") != workspace_id:
                continue
            results.append({"id": str(point.id), "collection": collection_name, "payload": payload})
        return results
