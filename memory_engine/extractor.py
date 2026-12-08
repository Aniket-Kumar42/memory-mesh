"""Claim, context, and dependency extraction (Gemini + zero-key local fallback)."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime

from memory_engine.temporal import extract_temporal_cues, utc_now_naive
from memory_engine.types import ExtractedClaim
from utils.config import get_settings

logger = logging.getLogger(__name__)

# Maps verb phrases to canonical predicates so "migrated to" aligns with "uses"
PREDICATE_CANONICAL_MAP: list[tuple[re.Pattern[str], str, bool]] = [
    (re.compile(r"\b(?:migrated\s+to|upgraded\s+to|switched\s+to|moved\s+to|updated\s+to)\b", re.I), "uses", True),
    (re.compile(r"\b(?:now\s+uses|now\s+runs\s+on|now\s+runs)\b", re.I), "uses", True),
    (re.compile(r"\b(?:uses|runs\s+on|runs|powered\s+by|is\s+running)\b", re.I), "uses", False),
    (re.compile(r"\b(?:depends\s+on|requires|relies\s+on)\b", re.I), "depends_on", False),
    (re.compile(r"\b(?:is\s+set\s+to|configured\s+to|set\s+to|is\s+now|is|are|has)\b", re.I), "has_state", False),
    (re.compile(r"\b(?:runs\s+every|runs\s+daily|runs|executes|scheduled)\b", re.I), "schedule", False),
    (re.compile(r"\b(?:located\s+in|hosted\s+in|deployed\s+in|deployed\s+on)\b", re.I), "hosted_in", False),
]

ENV_PATTERNS: dict[str, re.Pattern[str]] = {
    "production": re.compile(r"\b(?:in\s+prod(?:uction)?|production\s+env)\b", re.I),
    "staging": re.compile(r"\b(?:in\s+staging|staging\s+env)\b", re.I),
    "development": re.compile(r"\b(?:in\s+dev(?:elopment)?|local\s+dev)\b", re.I),
    "testing": re.compile(r"\b(?:in\s+test(?:ing)?|qa\s+env)\b", re.I),
}


def _strip_context_phrases(text: str) -> str:
    cleaned = text
    for pattern in ENV_PATTERNS.values():
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(
        r"\b(?:since|as\s+of|starting|effective|from|until|till|before|ended\s+on)\s+\d{4}-\d{2}-\d{2}\b",
        "",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,;")
    return cleaned


class LocalClaimExtractor:
    """Deterministic zero-key NLP parser for structured claims, context, and dependencies."""

    def extract(
        self,
        statement: str,
        *,
        context_env: str | None = None,
        context_domain: str | None = None,
        valid_from: datetime | None = None,
    ) -> ExtractedClaim:
        now = valid_from or utc_now_naive()
        cue_from, cue_to, is_historical = extract_temporal_cues(statement, now)
        effective_from = valid_from or cue_from

        detected_env = "global"
        for env_name, pattern in ENV_PATTERNS.items():
            if pattern.search(statement):
                detected_env = env_name
                break
        final_env = (context_env or detected_env or "global").lower().strip()
        final_domain = (context_domain or self._infer_domain(statement)).lower().strip()

        cleaned = _strip_context_phrases(statement)
        lower = cleaned.lower()

        polarity = "negative" if re.search(r"\b(?:no\s+longer|not|never|disabled|deprecated|removed)\b", lower) else "affirmative"

        subject = ""
        predicate = "asserts"
        object_value = cleaned
        is_migration = False

        # Handle "X upgraded from A to B"
        from_to_match = re.match(
            r"^(?P<subj>.+?)\s+(?:migrated|upgraded|changed|switched|moved)\s+from\s+.+?\s+to\s+(?P<obj>.+)$",
            cleaned,
            re.I,
        )
        if from_to_match:
            subject = from_to_match.group("subj").strip()
            object_value = from_to_match.group("obj").strip()
            predicate = "uses"
            is_migration = True
        else:
            for pattern, canon_pred, migration_flag in PREDICATE_CANONICAL_MAP:
                match = pattern.search(cleaned)
                if match:
                    left = cleaned[: match.start()].strip(" ,:-")
                    right = cleaned[match.end() :].strip(" ,:-")
                    if left and right:
                        subject = left
                        predicate = canon_pred
                        object_value = right
                        is_migration = migration_flag
                        break

        if not subject:
            tokens = cleaned.split()
            subject = " ".join(tokens[:2]) if len(tokens) >= 2 else (tokens[0] if tokens else "unknown")

        # Normalize trailing "on <entity>" in dependencies, e.g. "Python 3.10 on Server A"
        depends_on_terms: list[str] = []
        if predicate == "depends_on" or any(k in lower for k in ("depends on", "requires", "relies on")):
            dep_body = object_value
            if " on " in dep_body.lower():
                parts = re.split(r"\s+on\s+", dep_body, flags=re.I)
                depends_on_terms.extend([p.strip().lower() for p in parts if p.strip()])
            elif " using " in dep_body.lower():
                parts = re.split(r"\s+using\s+", dep_body, flags=re.I)
                depends_on_terms.extend([p.strip().lower() for p in parts if p.strip()])
            else:
                depends_on_terms.append(dep_body.lower())

        # Detect temporal migration cues even if predicate wasn't explicit
        if any(cue in lower for cue in ("migrated", "upgraded", "replaced by", "switched to", "now ")):
            is_migration = True
        if is_historical:
            is_migration = False

        tags = self._extract_tags(cleaned, final_env, final_domain)

        return ExtractedClaim(
            statement=statement.strip(),
            subject=self._normalize_subject(subject),
            predicate=predicate,
            object_value=object_value.strip(),
            polarity=polarity,
            is_migration=is_migration,
            is_refinement_hint=len(object_value.split()) >= 4,
            context_env=final_env,
            context_domain=final_domain,
            context_scope=f"{final_domain}:{final_env}",
            tags=tags,
            depends_on_terms=depends_on_terms,
            valid_from=effective_from,
            valid_to=cue_to,
            extraction_mode="local",
        )

    @staticmethod
    def _normalize_subject(subj: str) -> str:
        s = re.sub(r"^(?:the|a|an)\s+", "", subj.strip(), flags=re.I)
        s = re.sub(
            r"\b(?:still|currently|previously|formerly|apparently|reportedly|now)\b",
            "",
            s,
            flags=re.I,
        )
        return re.sub(r"\s+", " ", s).strip().lower()

    @staticmethod
    def _infer_domain(text: str) -> str:
        lower = text.lower()
        if any(w in lower for w in ("python", "server", "database", "backup", "api", "service", "redis", "port", "kubernetes")):
            return "infrastructure"
        if any(w in lower for w in ("user", "preference", "theme", "timezone", "language")):
            return "user_profile"
        if any(w in lower for w in ("policy", "retention", "compliance", "sla", "budget")):
            return "organization"
        return "general"

    @staticmethod
    def _extract_tags(text: str, env: str, domain: str) -> list[str]:
        tags = {env, domain}
        for token in re.findall(r"\b[a-zA-Z0-9_.-]{3,}\b", text.lower()):
            if token in {"python", "server", "billing", "backup", "redis", "api", "database", "port", "rate"}:
                tags.add(token)
        return sorted(tags)


class ClaimExtractor:
    """Uses Google Gemini when GEMINI_API_KEY is set, falling back cleanly to LocalClaimExtractor."""

    def __init__(self) -> None:
        self.local = LocalClaimExtractor()
        self.settings = get_settings()
        self._client = None

    def _get_client(self):
        if self._client is None and self.settings.has_gemini_key:
            from google import genai

            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def extract(
        self,
        statement: str,
        *,
        context_env: str | None = None,
        context_domain: str | None = None,
        valid_from: datetime | None = None,
    ) -> ExtractedClaim:
        base_claim = self.local.extract(
            statement,
            context_env=context_env,
            context_domain=context_domain,
            valid_from=valid_from,
        )
        if not self.settings.has_gemini_key:
            return base_claim

        try:
            client = self._get_client()
            prompt = (
                "Extract a normalized factual claim from the statement below as strict JSON.\n"
                "Keys: subject (lowercase string), predicate (short snake_case like uses, has_state, "
                "depends_on, schedule, hosted_in), object_value (string), polarity ('affirmative' or 'negative'), "
                "is_migration (boolean), context_env ('global'|'production'|'staging'|'development'|'testing'), "
                "context_domain ('infrastructure'|'organization'|'user_profile'|'general'), "
                "depends_on_terms (list of lowercase entity/technology strings this statement depends on).\n"
                f"Statement: {statement}"
            )
            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.0},
            )
            data = json.loads(response.text or "{}")
            return ExtractedClaim(
                statement=statement.strip(),
                subject=str(data.get("subject") or base_claim.subject).lower().strip(),
                predicate=str(data.get("predicate") or base_claim.predicate).lower().strip(),
                object_value=str(data.get("object_value") or base_claim.object_value).strip(),
                polarity=str(data.get("polarity") or base_claim.polarity),
                is_migration=bool(data.get("is_migration", base_claim.is_migration)),
                is_refinement_hint=base_claim.is_refinement_hint,
                context_env=(context_env or str(data.get("context_env") or base_claim.context_env)).lower(),
                context_domain=(context_domain or str(data.get("context_domain") or base_claim.context_domain)).lower(),
                context_scope=base_claim.context_scope,
                tags=base_claim.tags,
                depends_on_terms=[str(x).lower() for x in (data.get("depends_on_terms") or base_claim.depends_on_terms)],
                valid_from=base_claim.valid_from,
                valid_to=base_claim.valid_to,
                extraction_mode=f"gemini:{self.settings.gemini_model}",
            )
        except Exception as exc:
            logger.warning("Gemini extraction failed, falling back to local extractor: %s", exc)
            return base_claim
