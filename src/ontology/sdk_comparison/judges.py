"""Deterministic judges from GraphRAG SDK's public DedupJudge contract."""

from __future__ import annotations

import re

from graphrag_sdk import JudgeGroup, SetVerdict
from graphrag_sdk.storage.dedup_judges.base import DedupJudge

_STRUCTURAL_LABELS = frozenset({"__Entity__", "Unknown"})
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+")
_TRAILING_TYPE_WORDS = frozenset(
    {"service", "component", "datastore", "team", "incident", "decision"}
)


def normalize_ontology_surface(name: str) -> str:
    """Domain-agnostic surface normalization using only articles and ontology type suffixes."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", name.casefold()).strip()
    cleaned = _LEADING_ARTICLE_RE.sub("", cleaned).strip()
    tokens = cleaned.split()
    if len(tokens) >= 2 and tokens[-1] in _TRAILING_TYPE_WORDS:
        stem = " ".join(tokens[:-1])
        if len(stem) >= 3:
            return stem
    return cleaned


def _known_labels(entity) -> frozenset[str]:
    labels = getattr(entity, "labels", None) or []
    return frozenset(label for label in labels if label and label not in _STRUCTURAL_LABELS)


def _labels_compatible(left: frozenset[str], right: frozenset[str]) -> bool:
    if not left or not right:
        return True
    return not left.isdisjoint(right)


def _canonical_group_name(entities) -> str:
    def rank(entity) -> tuple[int, int, int, int, str]:
        name = entity.name.strip()
        lowered = name.casefold()
        has_leading_article = int(bool(_LEADING_ARTICLE_RE.match(lowered)))
        tokens = re.sub(r"[^a-z0-9]+", " ", lowered).strip().split()
        has_type_suffix = int(len(tokens) >= 2 and tokens[-1] in _TRAILING_TYPE_WORDS)
        is_all_lower = int(name == lowered)
        return (has_leading_article, has_type_suffix, is_all_lower, len(name), name)

    return min(entities, key=rank).name.strip()


class SpellingJudge(DedupJudge):
    async def judge(self, sets, *, retry: bool = False):
        verdicts = []
        for candidate_set in sets:
            by_name = {}
            for index, entity in enumerate(candidate_set.entities):
                by_name.setdefault(entity.name.casefold(), []).append(index)
            verdicts.append(
                SetVerdict(
                    groups=[
                        JudgeGroup(members=members)
                        for members in by_name.values()
                        if len(members) > 1
                    ]
                )
            )
        return verdicts

    def usage(self) -> dict[str, int]:
        return {"llm_calls": 0, "llm_failed": 0}


class OntologyNormalizedJudge(DedupJudge):
    """Domain-agnostic judge normalizing articles/ontology suffixes with label compatibility."""

    async def judge(self, sets, *, retry: bool = False):
        verdicts = []
        for candidate_set in sets:
            clusters: list[tuple[str, frozenset[str], list[int]]] = []
            for index, entity in enumerate(candidate_set.entities):
                stem = normalize_ontology_surface(entity.name)
                labels = _known_labels(entity)
                placed = False
                for cluster_idx, (c_stem, c_labels, members) in enumerate(clusters):
                    if c_stem == stem and _labels_compatible(c_labels, labels):
                        members.append(index)
                        clusters[cluster_idx] = (c_stem, c_labels | labels, members)
                        placed = True
                        break
                if not placed:
                    clusters.append((stem, labels, [index]))
            groups = []
            for _, _, members in clusters:
                if len(members) > 1:
                    chosen = _canonical_group_name([candidate_set.entities[idx] for idx in members])
                    groups.append(JudgeGroup(members=members, name=chosen))
            verdicts.append(SetVerdict(groups=groups))
        return verdicts

    def usage(self) -> dict[str, int]:
        return {"llm_calls": 0, "llm_failed": 0}
