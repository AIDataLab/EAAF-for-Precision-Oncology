"""Utilities for native audit statuses and warning codes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_STATUS_ORDER = {
    "AUDIT_FAILED": -1,
    "INSUFFICIENT_EVIDENCE": 0,
    "LOW_NATIVE_RELIABILITY": 1,
    "INTERMEDIATE_NATIVE_RELIABILITY": 2,
    "HIGH_NATIVE_RELIABILITY": 3,
}


def load_status_levels(status_file: Path | None = None) -> dict[str, int]:
    if status_file is None:
        return dict(DEFAULT_STATUS_ORDER)

    if not status_file.exists():
        raise FileNotFoundError(f"Status definition file not found: {status_file}")

    payload = json.loads(status_file.read_text(encoding="utf-8"))
    statuses = payload.get("native_statuses", {})

    if not statuses:
        raise ValueError(f"No native_statuses found in: {status_file}")

    return {
        str(name): int(meta["level"])
        for name, meta in statuses.items()
    }


def normalize_warning_codes(value: Any) -> list[str]:
    """
    Convert warning input into a deterministic unique string list.

    Accepted forms:
    - None / NaN
    - one string
    - JSON list string
    - list / tuple / set
    """
    if value is None:
        return []

    try:
        if value != value:
            return []
    except Exception:
        pass

    if isinstance(value, str):
        text = value.strip()

        if not text:
            return []

        if text.startswith("[") and text.endswith("]"):
            try:
                decoded = json.loads(text)
                return normalize_warning_codes(decoded)
            except json.JSONDecodeError:
                pass

        raw_items = text.replace("|", ";").split(";")
        return sorted({
            item.strip()
            for item in raw_items
            if item.strip()
        })

    if isinstance(value, Iterable) and not isinstance(value, (dict, bytes)):
        return sorted({
            str(item).strip()
            for item in value
            if str(item).strip()
        })

    return [str(value).strip()]


def normalize_evidence_scope(value: Any) -> list[str]:
    if value is None:
        return []

    try:
        if value != value:
            return []
    except Exception:
        pass

    if isinstance(value, str):
        text = value.strip()

        if not text:
            return []

        if text.startswith("[") and text.endswith("]"):
            try:
                return normalize_evidence_scope(json.loads(text))
            except json.JSONDecodeError:
                pass

        return sorted({
            item.strip()
            for item in text.replace("|", ";").split(";")
            if item.strip()
        })

    if isinstance(value, Iterable) and not isinstance(value, (dict, bytes)):
        return sorted({
            str(item).strip()
            for item in value
            if str(item).strip()
        })

    return [str(value).strip()]


def normalize_method_specific_metrics(value: Any) -> dict[str, Any]:
    if value is None:
        return {}

    try:
        if value != value:
            return {}
    except Exception:
        pass

    if isinstance(value, dict):
        return value

    if isinstance(value, str):
        text = value.strip()

        if not text:
            return {}

        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "method_specific_metrics must be a dict or valid JSON object."
            ) from exc

        if not isinstance(decoded, dict):
            raise ValueError(
                "method_specific_metrics JSON must decode to an object."
            )

        return decoded

    raise TypeError(
        "method_specific_metrics must be a dict, JSON object string, or null."
    )


def status_rank(status: str, levels: dict[str, int] | None = None) -> int:
    mapping = levels or DEFAULT_STATUS_ORDER
    return int(mapping.get(str(status), -999))
