"""The retrieval service: deterministic until the final answer.

Query path: link entities → walk the graph 1–2 hops → hybrid RRF search
(optionally filtered to chunks mentioning the graph-connected entities) →
dedupe → cross-encoder rerank → (chat only) LLM answer with citations.

`mode=hybrid` turns the graph off entirely, which is what makes the A/B
benchmark honest. Abstention: when the best reranked score stays under
ABSTAIN_SCORE_THRESHOLD, the system says so instead of guessing.
"""

import math
import time

from ontology.adapters.embeddings import Embedder, Reranker, build_embedder, build_reranker
from ontology.adapters.graph import FalkorGraphStore, GraphPath
from ontology.adapters.llm import OpenAICompatibleLLM
from ontology.adapters.vector import QdrantVectorStore
from ontology.config import Settings
from ontology.ingest.chunker import prefixed_text
from ontology.models import (
    ChatRequest,
    ChatResponse,
    RetrievalMode,
    ScoredPassage,
    SearchRequest,
    SearchResponse,
)
from ontology.retrieval.linker import build_alias_table, link_entities

_ANSWER_SYSTEM = """You answer questions about an engineering organization using only the \
provided passages and graph paths.

Rules:
- Use only the provided evidence. Cite [source#chunk] after every claim.
- If the evidence does not contain the answer, say so plainly.
- Keep the answer short and factual."""


def format_path(path: GraphPath) -> str:
    """Serialize a graph path for the LLM, preserving real edge direction:
    `a -[rel]-> b` when the edge runs forward along the path, `a <-[rel]- b`
    when it points backwards, `a -[rel]- b` when direction is unknown."""
    if not path.entities:
        return ""
    directed = len(path.directions) == len(path.predicates)
    parts = [path.entities[0]]
    for index, (predicate, entity) in enumerate(zip(path.predicates, path.entities[1:])):
        if directed:
            parts.append(f"-[{predicate}]->" if path.directions[index] else f"<-[{predicate}]-")
        else:
            parts.append(f"-[{predicate}]-")
        parts.append(entity)
    return " ".join(parts)


def _entity_label(entity_id: str, id_to_name: dict[str, str]) -> str:
    return id_to_name.get(entity_id) or entity_id.split(":", 1)[-1].replace("-", " ")


def _humanize_path(path: GraphPath, id_to_name: dict[str, str]) -> str:
    """Format a GraphPath with human-readable names for cross-encoder scoring."""
    if not path.entities:
        return ""
    directed = len(path.directions) == len(path.predicates)
    parts = [_entity_label(path.entities[0], id_to_name)]
    for index, (predicate, entity) in enumerate(zip(path.predicates, path.entities[1:])):
        rel = predicate.replace("_", " ")
        if directed:
            parts.append(f"-[{rel}]->" if path.directions[index] else f"<-[{rel}]-")
        else:
            parts.append(f"-[{rel}]-")
        parts.append(_entity_label(entity, id_to_name))
    return " ".join(parts)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _logit_boost(score: float, delta: float) -> float:
    """Bayesian log-odds update: sigmoid(logit(p) + delta).

    Strongest where the cross-encoder is uncertain (multi-hop bridges),
    strictly monotonic in (0, 1) so high-confidence scores never saturate
    into 1.0 ties or let a 0.77 chunk overtake a 0.985 single-hop match.
    """
    if delta <= 0.0 or score <= 0.0 or score >= 1.0:
        return score
    clamped = min(max(score, 1e-6), 1.0 - 1e-6)
    logit = math.log(clamped / (1.0 - clamped))
    return 1.0 / (1.0 + math.exp(-(logit + delta)))


class Retriever:
    def __init__(
        self,
        settings: Settings,
        *,
        graph: FalkorGraphStore | None = None,
        vector: QdrantVectorStore | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm: OpenAICompatibleLLM | None = None,
        use_curated_aliases: bool = True,
    ) -> None:
        self._settings = settings
        self._graph = graph or FalkorGraphStore(settings)
        self._vector = vector or QdrantVectorStore(settings)
        self._embedder = embedder or build_embedder(settings)
        self._reranker = reranker or build_reranker(settings)
        self._llm = llm or OpenAICompatibleLLM(settings)
        self._use_curated_aliases = use_curated_aliases

    def search(self, request: SearchRequest) -> SearchResponse:
        total_start = time.perf_counter()
        latency: dict[str, float] = {}
        graph_mode = request.mode is RetrievalMode.ONTOLOGY_GRAPH

        entity_ids: list[str] = []
        paths: list[GraphPath] = []
        relevant_paths: list[GraphPath] = []
        id_to_name: dict[str, str] = {}
        if graph_mode:
            stage = time.perf_counter()
            graph_entities = self._graph.list_entities()
            id_to_name = dict(graph_entities)
            aliases = (
                build_alias_table(graph_entities)
                if self._use_curated_aliases
                else build_alias_table(graph_entities, base={})
            )
            entity_ids = link_entities(request.query, aliases=aliases)
            latency["link"] = _elapsed_ms(stage)
            if entity_ids:
                stage = time.perf_counter()
                paths = self._graph.traverse(entity_ids, self._settings.graph_max_hops)
                relevant_paths = self._select_relevant_paths(request.query, paths, id_to_name)
                latency["graph"] = _elapsed_ms(stage)

        stage = time.perf_counter()
        query_vector = self._embedder.embed_query(request.query)
        latency["embed"] = _elapsed_ms(stage)

        seed_set = set(entity_ids)
        all_connected = sorted({e for path in paths for e in path.entities} | seed_set)
        active_connected = sorted({e for path in relevant_paths for e in path.entities} | seed_set)
        hop_entities = set(active_connected) - seed_set
        provenance_ids = sorted({cid for path in relevant_paths for cid in path.chunk_ids if cid})
        bridge_names = [_entity_label(eid, id_to_name) for eid in sorted(hop_entities)][:8]
        expanded_query = f"{request.query} ({', '.join(bridge_names)})" if bridge_names else ""
        stage = time.perf_counter()
        hits = []
        if graph_mode and provenance_ids:
            # Provenance recall: fetch the exact chunks that justified the
            # relevant graph edges, even when query similarity misses them.
            hits.extend(self._vector.get_by_ids(provenance_ids))
        if graph_mode and expanded_query:
            # Bridge-expanded recall: search Qdrant using hop-discovered entity names
            # to close the hop-2 vocabulary gap deterministically.
            expanded_vector = self._embedder.embed_query(expanded_query)
            hits.extend(
                self._vector.query(
                    dense=expanded_vector.dense,
                    sparse_indices=expanded_vector.sparse_indices,
                    sparse_values=expanded_vector.sparse_values,
                    limit=min(15, self._settings.rerank_candidates),
                    entity_ids=active_connected,
                )
            )
        elif graph_mode and all_connected:
            # Fallback graph-filtered recall when path gating stays inactive.
            hits.extend(
                self._vector.query(
                    dense=query_vector.dense,
                    sparse_indices=query_vector.sparse_indices,
                    sparse_values=query_vector.sparse_values,
                    limit=self._settings.rerank_candidates,
                    entity_ids=all_connected,
                )
            )
        # Unfiltered recall always runs: the graph widens and re-weights,
        # it never restricts — chunks without entity tags stay reachable.
        hits.extend(
            self._vector.query(
                dense=query_vector.dense,
                sparse_indices=query_vector.sparse_indices,
                sparse_values=query_vector.sparse_values,
                limit=self._settings.rerank_candidates,
            )
        )
        latency["search"] = _elapsed_ms(stage)

        stage = time.perf_counter()
        deduped = list({hit.chunk.id: hit for hit in hits}.values())
        top_k = request.top_k or self._settings.top_k
        scored = self._rerank(request.query, deduped, len(deduped))
        # Abstention uses raw pre-expansion scores so graph bridges can never
        # push an out-of-scope query over ABSTAIN_SCORE_THRESHOLD.
        abstained = not scored or scored[0].score < self._settings.abstain_score_threshold
        if graph_mode and not abstained and expanded_query:
            scored = self._apply_bridge_rescore(
                expanded_query, scored, set(provenance_ids), hop_entities
            )
        if graph_mode and not abstained and (provenance_ids or hop_entities):
            scored = self._boost_graph_evidence(scored, set(provenance_ids), hop_entities)
        passages = scored[:top_k]
        latency["rerank"] = _elapsed_ms(stage)

        latency["total"] = _elapsed_ms(total_start)
        return SearchResponse(
            query=request.query,
            mode=request.mode,
            passages=[] if abstained else passages,
            graph_paths=(
                [format_path(path) for path in (relevant_paths or paths)] if graph_mode else []
            ),
            latency_ms=latency,
            abstained=abstained,
        )

    def answer(self, request: ChatRequest) -> ChatResponse:
        search = self.search(SearchRequest(query=request.message, mode=request.mode))
        return answer_from_search(search, request.message, self._llm)

    def _select_relevant_paths(
        self,
        query: str,
        paths: list[GraphPath],
        id_to_name: dict[str, str],
    ) -> list[GraphPath]:
        """Score traversed paths against the query so non-relational single-hop
        questions skip bridge expansion and noisy 2-hop branches are pruned."""
        unique_paths: list[GraphPath] = []
        seen: set[str] = set()
        for path in paths:
            key = format_path(path)
            if key and key not in seen:
                seen.add(key)
                unique_paths.append(path)
        if not unique_paths:
            return []
        readable = [_humanize_path(path, id_to_name) for path in unique_paths]
        ranked = self._reranker.rerank(
            query,
            readable,
            min(len(unique_paths), self._settings.graph_bridge_max_paths),
        )
        return [
            unique_paths[index]
            for index, score in ranked
            if 0 <= index < len(unique_paths) and score >= self._settings.graph_path_threshold
        ]

    def _apply_bridge_rescore(
        self,
        expanded_query: str,
        scored: list[ScoredPassage],
        provenance_ids: set[str],
        hop_entities: set[str],
    ) -> list[ScoredPassage]:
        """Rescore only provenance/hop-entity chunks against the entity-enriched
        query, bounded by GRAPH_BRIDGE_WEIGHT so hop-2 evidence lifts into top-5
        without displacing >=0.95 raw single-hop rank-1 matches."""
        bridge_indices = [
            idx
            for idx, passage in enumerate(scored)
            if passage.chunk.id in provenance_ids or (hop_entities & set(passage.chunk.entity_ids))
        ]
        if not bridge_indices:
            return scored
        bridge_docs = [prefixed_text(scored[idx].chunk) for idx in bridge_indices]
        bridge_ranked = self._reranker.rerank(expanded_query, bridge_docs, len(bridge_indices))
        updated = list(scored)
        for local_idx, exp_score in bridge_ranked:
            if not (0 <= local_idx < len(bridge_indices)):
                continue
            orig_idx = bridge_indices[local_idx]
            fused = max(updated[orig_idx].score, exp_score * self._settings.graph_bridge_weight)
            updated[orig_idx] = ScoredPassage(chunk=updated[orig_idx].chunk, score=fused)
        return updated

    def _rerank(self, query: str, hits: list[ScoredPassage], top_k: int) -> list[ScoredPassage]:
        if not hits:
            return []
        ranked = self._reranker.rerank(query, [prefixed_text(hit.chunk) for hit in hits], top_k)
        return [ScoredPassage(chunk=hits[index].chunk, score=score) for index, score in ranked]

    def _boost_graph_evidence(
        self,
        passages: list[ScoredPassage],
        provenance_ids: set[str],
        hop_entities: set[str],
    ) -> list[ScoredPassage]:
        """Apply a log-odds boost to provenance chunks from traversed edges and
        chunks mentioning hop-discovered entities before slicing top_k.
        Seed-only chunks stay unboosted so the graph promotes multi-hop bridges
        without diluting rankings or saturating high single-hop scores."""
        prov_delta = self._settings.graph_provenance_boost
        hop_delta = self._settings.graph_boost
        boosted: list[ScoredPassage] = []
        for passage in passages:
            if passage.chunk.id in provenance_ids:
                score = _logit_boost(passage.score, prov_delta)
            elif hop_entities & set(passage.chunk.entity_ids):
                score = _logit_boost(passage.score, hop_delta)
            else:
                score = passage.score
            boosted.append(ScoredPassage(chunk=passage.chunk, score=score))
        return sorted(boosted, key=lambda passage: passage.score, reverse=True)


def answer_from_search(
    search: SearchResponse,
    message: str,
    llm: OpenAICompatibleLLM,
) -> ChatResponse:
    if search.abstained:
        return ChatResponse(
            answer="I don't have enough reliable information to answer that.",
            mode=search.mode,
            abstained=True,
            latency_ms=search.latency_ms,
        )

    labels = [f"{p.chunk.source_uri}#{p.chunk.index}" for p in search.passages]
    evidence = "\n\n".join(f"[{label}] {p.chunk.text}" for label, p in zip(labels, search.passages))
    prompt = f"Question: {message}\n\nPassages:\n{evidence}"
    if search.graph_paths:
        prompt += "\n\nGraph paths:\n" + "\n".join(search.graph_paths)

    stage = time.perf_counter()
    answer_text = llm.chat(system=_ANSWER_SYSTEM, message=prompt)
    latency = dict(search.latency_ms)
    latency["answer"] = _elapsed_ms(stage)
    latency["total"] = round(latency["total"] + latency["answer"], 2)
    return ChatResponse(
        answer=answer_text,
        mode=search.mode,
        citations=labels,
        abstained=False,
        latency_ms=latency,
    )
