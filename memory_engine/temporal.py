"""Temporal reasoning utilities: parsing cues, validity intervals, and time-travel checks."""

from __future__ import annotations

import re
from datetime import datetime, timezone

from dateutil import parser as date_parser


def normalize_dt(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def utc_now_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def parse_temporal_input(value: str | datetime | None) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return normalize_dt(value)
    parsed = date_parser.parse(value)
    return normalize_dt(parsed)


def extract_temporal_cues(statement: str, default_now: datetime) -> tuple[datetime, datetime | None, bool]:
    """
    Detect explicit ISO date bounds or historical/migration cues from text.
    Returns (valid_from, valid_to, is_historical_claim).
    """
    text = statement.strip()
    lower = text.lower()
    valid_from = default_now
    valid_to: datetime | None = None
    is_historical = False

    # Look for 'until YYYY-MM-DD' or 'ended YYYY-MM-DD'
    until_match = re.search(r"\b(?:until|till|before|ended\s+on)\s+(\d{4}-\d{2}-\d{2})\b", lower)
    if until_match:
        valid_to = parse_temporal_input(until_match.group(1))
        is_historical = valid_to is not None and valid_to <= default_now

    # Look for 'since YYYY-MM-DD' or 'as of YYYY-MM-DD' or 'from YYYY-MM-DD'
    since_match = re.search(
        r"\b(?:since|as\s+of|starting|effective|from)\s+(\d{4}-\d{2}-\d{2})\b", lower
    )
    if since_match:
        parsed_from = parse_temporal_input(since_match.group(1))
        if parsed_from is not None:
            valid_from = parsed_from

    if any(cue in lower for cue in ("previously ", "formerly ", "used to ", "historically ")):
        is_historical = True
        if valid_to is None:
            valid_to = default_now

    return valid_from, valid_to, is_historical


def is_valid_at(valid_from: datetime, valid_to: datetime | None, as_of: datetime) -> bool:
    """Half-open interval [valid_from, valid_to) validity check."""
    vf = normalize_dt(valid_from)
    vt = normalize_dt(valid_to)
    target = normalize_dt(as_of)
    if vf is None or target is None:
        return False
    if target < vf:
        return False
    if vt is not None and target >= vt:
        return False
    return True


def compute_temporal_status(
    valid_from: datetime,
    valid_to: datetime | None,
    reference_now: datetime | None = None,
) -> str:
    now = normalize_dt(reference_now) or utc_now_naive()
    vf = normalize_dt(valid_from) or now
    vt = normalize_dt(valid_to)

    if vf > now:
        return "scheduled"
    if vt is not None and vt <= now:
        return "historical"
    return "current"
