"""Contradiction detection and resolution policy (REPLACE / MODIFY / COEXIST / REJECT)."""

from __future__ import annotations

import json
import logging
import re

from database.models import MemoryNode
from memory_engine.temporal import normalize_dt, utc_now_naive
from memory_engine.types import ExtractedClaim, ResolutionDecision
from utils.config import get_settings
from utils.embeddings import EmbeddingIndex

logger = logging.getLogger(__name__)


def _extract_numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", text.lower())


def _normalize_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_.]+", text.lower()))


def _effective_trust(reliability: float, confidence: float) -> float:
    return round(0.6 * reliability + 0.4 * confidence, 4)


def _node_trust(node: MemoryNode) -> float:
    if node.provenance_records:
        max_rel = max(p.reliability_score for p in node.provenance_records)
    else:
        max_rel = node.confidence
    return _effective_trust(max_rel, node.confidence)


class ContradictionEngine:
    """Evaluates incoming claims against existing candidate memories."""

    def __init__(self, embedding_index: EmbeddingIndex) -> None:
        self.embeddings = embedding_index
        self.settings = get_settings()
        self._client = None

    def _get_client(self):
        if self._client is None and self.settings.has_gemini_key:
            from google import genai

            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def evaluate(
        self,
        claim: ExtractedClaim,
        candidates: list[MemoryNode],
        *,
        incoming_reliability: float,
        incoming_confidence: float,
    ) -> ResolutionDecision:
        if not candidates:
            return ResolutionDecision(
                action="INSERT",
                reason="No existing related memory found; stored as new active memory.",
                confidence_after=incoming_confidence,
                mark_new_status="active",
                evaluation_mode="local",
            )

        best_candidate: MemoryNode | None = None
        best_score = -1.0

        for cand in candidates:
            if cand.status == "rejected":
                continue
            score = self._candidate_relevance(claim, cand)
            if score > best_score:
                best_score = score
                best_candidate = cand

        if best_candidate is None or best_score < 0.45:
            return ResolutionDecision(
                action="INSERT",
                reason="No conflicting or overlapping existing memory exceeded relevance threshold.",
                confidence_after=incoming_confidence,
                mark_new_status="active",
                evaluation_mode="local",
            )

        decision = self._evaluate_pair(
            claim,
            best_candidate,
            incoming_reliability=incoming_reliability,
            incoming_confidence=incoming_confidence,
        )

        # Optional Gemini verification/enrichment when API key is configured
        if self.settings.has_gemini_key and decision.action in {"REPLACE", "MODIFY", "COEXIST", "REJECT"}:
            decision = self._gemini_verify(
                claim,
                best_candidate,
                decision,
                incoming_reliability=incoming_reliability,
                incoming_confidence=incoming_confidence,
            )
        return decision

    def _candidate_relevance(self, claim: ExtractedClaim, cand: MemoryNode) -> float:
        subj_match = 1.0 if claim.subject == cand.subject else (
            0.7 if (claim.subject in cand.subject or cand.subject in claim.subject) else 0.0
        )
        pred_match = 1.0 if claim.predicate == cand.predicate else 0.35
        sim = self.embeddings.similarity(claim.statement, cand.statement)

        if claim.context_env == cand.context_env:
            env_weight = 1.0
        elif "global" in {claim.context_env, cand.context_env}:
            env_weight = 0.85
        else:
            # Prefer same-environment candidates over cross-environment ones
            env_weight = 0.35

        # Active/disputed memories take precedence over already-superseded history
        status_weight = 1.0 if cand.status in {"active", "disputed", "needs_review"} else 0.35
        raw = (0.40 * subj_match + 0.15 * pred_match + 0.30 * sim + 0.15 * env_weight) * status_weight
        if env_weight < 0.5:
            raw *= 0.65
        return raw

    def _evaluate_pair(
        self,
        claim: ExtractedClaim,
        existing: MemoryNode,
        *,
        incoming_reliability: float,
        incoming_confidence: float,
    ) -> ResolutionDecision:
        # 1. Context isolation check (e.g., production vs staging)
        if (
            claim.context_env != existing.context_env
            and claim.context_env != "global"
            and existing.context_env != "global"
        ):
            return ResolutionDecision(
                action="COEXIST",
                reason=(
                    f"Context scopes differ ('{claim.context_env}' vs '{existing.context_env}'); "
                    "both memories remain active in their respective environments."
                ),
                target_memory_id=existing.id,
                edge_type="COEXISTS_WITH",
                confidence_after=incoming_confidence,
                mark_new_status="active",
                evaluation_mode="local",
            )

        # If existing is already historical/superseded, do not conflict with history directly
        if existing.status == "superseded":
            return ResolutionDecision(
                action="INSERT",
                reason=f"Existing candidate #{existing.id} is already historical; storing new active memory.",
                confidence_after=incoming_confidence,
                mark_new_status="active",
                evaluation_mode="local",
            )

        old_obj = existing.object_value.strip().lower()
        new_obj = claim.object_value.strip().lower()
        old_tokens = _normalize_tokens(old_obj)
        new_tokens = _normalize_tokens(new_obj)
        old_nums = _extract_numbers(old_obj)
        new_nums = _extract_numbers(new_obj)

        new_trust = _effective_trust(incoming_reliability, incoming_confidence)
        existing_trust = _node_trust(existing)
        claim_vf = normalize_dt(claim.valid_from) or utc_now_naive()
        existing_vf = normalize_dt(existing.valid_from) or utc_now_naive()

        # 2. Exact / semantic duplicate corroboration
        if (old_obj == new_obj or (old_tokens == new_tokens and old_tokens)) and claim.polarity == existing.polarity:
            boosted = round(min(0.99, max(existing.confidence, incoming_confidence) + 0.05), 2)
            return ResolutionDecision(
                action="COEXIST",
                reason=(
                    f"Corroborates existing active memory #{existing.id} without duplicating it; "
                    f"confidence boosted from {existing.confidence:.2f} to {boosted:.2f}."
                ),
                target_memory_id=existing.id,
                edge_type="CORROBORATES",
                confidence_after=boosted,
                mark_new_status="corroborated",
                evaluation_mode="local",
            )

        # 3. Refinement / Modification check (strictly adds detail without conflicting numbers/polarity)
        numbers_compatible = (old_nums == new_nums) or (not old_nums and bool(new_nums))
        if (
            claim.polarity == existing.polarity
            and numbers_compatible
            and old_tokens
            and old_tokens.issubset(new_tokens)
            and len(new_tokens) > len(old_tokens)
        ):
            merged_conf = round(max(existing.confidence, incoming_confidence), 2)
            return ResolutionDecision(
                action="MODIFY",
                reason=(
                    f"New statement refines memory #{existing.id} with additional detail "
                    f"('{existing.object_value}' -> '{claim.object_value}')."
                ),
                target_memory_id=existing.id,
                edge_type="MODIFIES",
                confidence_after=merged_conf,
                mark_existing_status="modified",
                mark_new_status="active",
                evaluation_mode="local",
            )

        # 4. Contradictory / Mutually Exclusive Claims
        # 4a. Reject if incoming claim is strictly older OR significantly lower trust
        if claim_vf < existing_vf and not claim.is_migration:
            return ResolutionDecision(
                action="REJECT",
                reason=(
                    f"Incoming timestamp ({claim_vf.isoformat()}) predates active memory #{existing.id} "
                    f"({existing_vf.isoformat()}); rejected as stale."
                ),
                target_memory_id=existing.id,
                edge_type="CONTRADICTS",
                confidence_after=incoming_confidence,
                mark_new_status="rejected",
                evaluation_mode="local",
            )

        if new_trust + 0.15 < existing_trust:
            return ResolutionDecision(
                action="REJECT",
                reason=(
                    f"Source trust ({new_trust:.2f}) is materially lower than active memory #{existing.id} "
                    f"({existing_trust:.2f}); rejected to protect memory integrity."
                ),
                target_memory_id=existing.id,
                edge_type="CONTRADICTS",
                confidence_after=incoming_confidence,
                mark_new_status="rejected",
                evaluation_mode="local",
            )

        # 4b. Replace if explicit migration/upgrade OR higher/authoritative trust
        if claim.is_migration or (new_trust >= existing_trust + 0.08) or (incoming_reliability >= 0.88):
            return ResolutionDecision(
                action="REPLACE",
                reason=(
                    f"New claim supersedes memory #{existing.id} "
                    f"('{existing.object_value}' -> '{claim.object_value}'). "
                    f"Previous memory archived as historical."
                ),
                target_memory_id=existing.id,
                edge_type="SUPERSEDES",
                confidence_after=incoming_confidence,
                mark_existing_status="superseded",
                mark_new_status="active",
                evaluation_mode="local",
            )

        # 4c. Ambiguous peer-trust conflict -> Coexist as disputed for review
        return ResolutionDecision(
            action="COEXIST",
            reason=(
                f"Peer-trust conflict with memory #{existing.id} "
                f"(trust {new_trust:.2f} vs {existing_trust:.2f}) and no migration cue; "
                "both retained as disputed for review."
            ),
            target_memory_id=existing.id,
            edge_type="CONTRADICTS",
            confidence_after=incoming_confidence,
            mark_existing_status="disputed",
            mark_new_status="disputed",
            evaluation_mode="local",
        )

    def _gemini_verify(
        self,
        claim: ExtractedClaim,
        existing: MemoryNode,
        fallback: ResolutionDecision,
        *,
        incoming_reliability: float,
        incoming_confidence: float,
    ) -> ResolutionDecision:
        try:
            client = self._get_client()
            prompt = (
                "You are a conflict-aware AI memory arbiter.\n"
                "Compare the EXISTING memory and INCOMING claim and return JSON with keys:\n"
                "- action: one of 'REPLACE', 'MODIFY', 'COEXIST', 'REJECT'\n"
                "- reason: concise 1-sentence technical explanation\n\n"
                f"EXISTING: '{existing.statement}' (env={existing.context_env}, "
                f"valid_from={existing.valid_from.isoformat()}, trust={_node_trust(existing):.2f})\n"
                f"INCOMING: '{claim.statement}' (env={claim.context_env}, "
                f"is_migration={claim.is_migration}, valid_from={claim.valid_from.isoformat() if claim.valid_from else 'now'}, "
                f"trust={_effective_trust(incoming_reliability, incoming_confidence):.2f})\n"
                f"Heuristic preliminary action: {fallback.action}"
            )
            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.0},
            )
            data = json.loads(response.text or "{}")
            action = str(data.get("action", "")).upper().strip()
            reason = str(data.get("reason", "")).strip()
            if action not in {"REPLACE", "MODIFY", "COEXIST", "REJECT"}:
                return fallback

            edge_map = {
                "REPLACE": ("SUPERSEDES", "superseded", "active"),
                "MODIFY": ("MODIFIES", "modified", "active"),
                "REJECT": ("CONTRADICTS", None, "rejected"),
                "COEXIST": (
                    fallback.edge_type or "COEXISTS_WITH",
                    fallback.mark_existing_status,
                    fallback.mark_new_status if action == fallback.action else "active",
                ),
            }
            edge_type, mark_existing, mark_new = edge_map[action]
            return ResolutionDecision(
                action=action,
                reason=reason or fallback.reason,
                target_memory_id=existing.id,
                edge_type=edge_type,
                confidence_after=fallback.confidence_after,
                mark_existing_status=mark_existing,
                mark_new_status=mark_new,
                evaluation_mode=f"gemini:{self.settings.gemini_model}",
            )
        except Exception as exc:
            logger.warning("Gemini contradiction arbitration failed, using local decision: %s", exc)
            return fallback
