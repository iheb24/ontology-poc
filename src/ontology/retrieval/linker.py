"""Entity linking: map words in a question to canonical entity IDs.

Deterministic, no LLM: canonical-ID passthrough, then longest-first alias
substring matching with word boundaries, so "session cache" claims its span
before "cache" and "cached" matches nothing.
"""

import re

from ontology.ontology import ALIASES
from ontology.ontology.types import EntityType

_CANONICAL_ID = re.compile(r"[a-z][a-z0-9]*:[a-z0-9][a-z0-9-]*")


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _overlaps(span: tuple[int, int], claimed: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(
        start < claimed_end and claimed_start < end for claimed_start, claimed_end in claimed
    )


def build_alias_table(
    graph_entities: list[tuple[str, str]] | None = None,
    base: dict[str, str] | None = None,
) -> dict[str, str]:
    """Combine ingested graph node names with curated aliases.

    Graph-derived entries let new corpora link automatically; static ALIASES
    overlay on top so curated disambiguations always take precedence.
    """
    table: dict[str, str] = {}
    valid_types = set(EntityType)
    for entity_id, name in graph_entities or []:
        key = _normalize(name)
        if len(key) >= 3 and entity_id.split(":", 1)[0] in valid_types:
            table[key] = entity_id
    table.update(ALIASES if base is None else base)
    return table


def link_entities(question: str, aliases: dict[str, str] | None = None) -> list[str]:
    """Return the canonical entity IDs mentioned in the question (deduplicated,
    longest surface forms win). Empty when nothing links — the caller then
    simply skips the graph hop."""
    table = ALIASES if aliases is None else aliases
    text = _normalize(question)
    found: list[str] = []
    claimed: list[tuple[int, int]] = []

    for match in _CANONICAL_ID.finditer(text):
        type_part = match.group(0).split(":", 1)[0]
        if type_part in set(EntityType):
            found.append(match.group(0))
            claimed.append(match.span())

    for alias in sorted(table, key=len, reverse=True):
        for match in re.finditer(rf"\b{re.escape(alias)}\b", text):
            if not _overlaps(match.span(), claimed):
                found.append(table[alias])
                claimed.append(match.span())

    return list(dict.fromkeys(found))
