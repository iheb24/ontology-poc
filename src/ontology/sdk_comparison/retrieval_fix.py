"""Diagnostic ablation: MultiPathRetrieval with cross-encoder + graph-provenance logit boost."""

from __future__ import annotations

import asyncio
from typing import Any

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.exceptions import LatencyBudgetExceededError
from graphrag_sdk.core.models import Ontology, RawSearchResult
from graphrag_sdk.core.providers import Embedder, LLMInterface
from graphrag_sdk.retrieval.strategies.chunk_retrieval import (
    fetch_chunk_documents,
    retrieve_chunks,
)
from graphrag_sdk.retrieval.strategies.cypher_generation import execute_cypher_retrieval
from graphrag_sdk.retrieval.strategies.entity_discovery import (
    discover_entities,
    expand_sibling_entities,
    fetch_entity_attributes,
    is_enumeration_query,
    search_relates_edges,
)
from graphrag_sdk.retrieval.strategies.multi_path import (
    MultiPathRetrieval,
    _unpack_gather_result,
)
from graphrag_sdk.retrieval.strategies.path_router import RETRIEVAL_PATHS, all_paths
from graphrag_sdk.retrieval.strategies.relationship_expansion import expand_relationships
from graphrag_sdk.retrieval.strategies.result_assembly import (
    assemble_raw_result,
    detect_question_type,
    filter_facts_by_relevance,
)

from ontology.adapters.embeddings import Reranker
from ontology.retrieval.service import _logit_boost


class GraphBoostedMultiPathRetrieval(MultiPathRetrieval):
    """Diagnostic ablation fixing SDK cosine-collapse in _rerank_chunk_ids.

    Runs the exact SDK discovery, expansion, and chunk-candidate paths (1-7),
    then scores candidate chunks with the shared cross-encoder and applies
    log-odds boosts to chunks linked via 1-hop MENTIONED_IN and 2-hop
    RELATES->MENTIONED_IN edges before slicing chunk_top_k.
    """

    def __init__(
        self,
        graph_store: Any,
        vector_store: Any,
        embedder: Embedder,
        llm: LLMInterface,
        *,
        reranker: Reranker,
        graph_boost: float = 0.25,
        graph_provenance_boost: float = 0.40,
        chunk_top_k: int = 20,
        max_entities: int = 30,
        max_relationships: int = 20,
        rel_top_k: int = 15,
        enable_cypher: bool = False,
        router: Any | None = None,
        ontology: Ontology | None = None,
    ) -> None:
        super().__init__(
            graph_store=graph_store,
            vector_store=vector_store,
            embedder=embedder,
            llm=llm,
            chunk_top_k=chunk_top_k,
            max_entities=max_entities,
            max_relationships=max_relationships,
            rel_top_k=rel_top_k,
            enable_cypher=enable_cypher,
            router=router,
            ontology=ontology,
        )
        self._reranker = reranker
        self._graph_boost = graph_boost
        self._graph_provenance_boost = graph_provenance_boost

    async def _graph_provenance_sets(
        self,
        entity_list: list[tuple[str, dict]],
        candidate_ids: set[str],
        ctx: Context,
    ) -> tuple[set[str], set[str]]:
        """Identify candidate chunks reachable via 1-hop MENTIONED_IN or 2-hop RELATES."""
        one_hop: set[str] = set()
        two_hop: set[str] = set()
        if not entity_list or not candidate_ids:
            return one_hop, two_hop

        eids_1 = [eid for eid, _ in entity_list[:15]]
        try:
            ctx.ensure_budget("1-hop provenance lookup")
            res = await self._graph.query_raw(
                "UNWIND $eids AS eid "
                "MATCH (:__Entity__ {id: eid})-[:MENTIONED_IN]->(c:Chunk) "
                "WHERE c.id IN $cids "
                "RETURN DISTINCT c.id",
                {"eids": eids_1, "cids": sorted(candidate_ids)},
            )
            one_hop = {row[0] for row in res.result_set if row and row[0]}
        except LatencyBudgetExceededError:
            raise
        except Exception:
            pass

        eids_2 = [eid for eid, _ in entity_list[:10]]
        try:
            ctx.ensure_budget("2-hop provenance lookup")
            res = await self._graph.query_raw(
                "UNWIND $eids AS eid "
                "MATCH (:__Entity__ {id: eid})-[:RELATES]-(:__Entity__)-[:MENTIONED_IN]->(c:Chunk) "
                "WHERE c.id IN $cids "
                "RETURN DISTINCT c.id",
                {"eids": eids_2, "cids": sorted(candidate_ids)},
            )
            two_hop = {row[0] for row in res.result_set if row and row[0]}
        except LatencyBudgetExceededError:
            raise
        except Exception:
            pass

        return one_hop, two_hop - one_hop

    def _rerank_and_boost(
        self,
        query: str,
        candidate_chunks: dict[str, str],
        chunk_doc_map: dict[str, str],
        one_hop_ids: set[str],
        two_hop_ids: set[str],
        chunk_top_k: int,
    ) -> tuple[list[str], dict[str, float], float | None]:
        if not candidate_chunks:
            return [], {}, None
        cids = list(candidate_chunks.keys())
        docs = [
            (
                f"{chunk_doc_map[cid]}\n\n{candidate_chunks[cid]}"
                if cid in chunk_doc_map
                else candidate_chunks[cid]
            )
            for cid in cids
        ]
        ranked = self._reranker.rerank(query, docs, len(docs))
        raw_top_score = max((float(score) for _, score in ranked), default=None)
        boosted: list[tuple[str, float]] = []
        for idx, score in ranked:
            if not (0 <= idx < len(cids)):
                continue
            cid = cids[idx]
            val = float(score)
            if cid in one_hop_ids:
                val = _logit_boost(val, self._graph_provenance_boost)
            elif cid in two_hop_ids:
                val = _logit_boost(val, self._graph_boost)
            boosted.append((cid, val))
        boosted.sort(key=lambda item: item[1], reverse=True)
        sliced = boosted[:chunk_top_k]
        return [cid for cid, _ in sliced], {cid: score for cid, score in sliced}, raw_top_score

    async def _execute(
        self,
        query: str,
        ctx: Context,
        **kwargs: Any,
    ) -> RawSearchResult:
        chunk_top_k = int(kwargs.get("chunk_top_k", self._chunk_top_k))
        max_entities = int(kwargs.get("max_entities", self._max_entities))
        max_relationships = int(kwargs.get("max_relationships", self._max_relationships))
        rel_top_k = int(kwargs.get("rel_top_k", self._rel_top_k))
        max_facts_out = int(kwargs.get("max_facts_out", 15))
        max_passages_out = int(kwargs.get("max_passages_out", chunk_top_k))

        ctx.ensure_budget("MultiPath keyword extraction")
        simple_kw, llm_kw = await self._extract_keywords(query, ctx)
        all_keywords = llm_kw[:8] + simple_kw

        ctx.ensure_budget("MultiPath question embedding")
        query_vector = await self._embedder.aembed_query(
            query,
            timeout=ctx.provider_timeout_seconds("MultiPath question embedding"),
        )
        self.last_query_vector = query_vector

        plan: set[str] = all_paths()
        if self._router is not None:
            try:
                planned = await self._router.plan(query, ctx)
                plan = set(planned) & set(RETRIEVAL_PATHS) or all_paths()
            except LatencyBudgetExceededError:
                raise
            except Exception:
                plan = all_paths()
            if "expansion" in plan and not plan & {"entity_cypher", "entity_fulltext", "relates"}:
                plan.update({"entity_cypher", "entity_fulltext"})

        run_relates = "relates" in plan
        fact_strings_scored: list[tuple[str, float]] = []
        rel_entities: dict[str, dict] = {}
        cypher_facts: list = []
        cypher_entities: dict[str, dict] = {}
        if self._enable_cypher:
            coros = [
                execute_cypher_retrieval(
                    self._graph, self._llm, query, ontology=self._ontology, ctx=ctx
                )
            ]
            if run_relates:
                coros.insert(
                    0, search_relates_edges(self._vector, query_vector, rel_top_k, ctx=ctx)
                )
            results = await asyncio.gather(*coros, return_exceptions=True)
            if run_relates:
                fact_strings_scored, rel_entities = _unpack_gather_result(results[0], ([], {}))
                cypher_facts, cypher_entities = _unpack_gather_result(results[1], ([], {}))
            else:
                cypher_facts, cypher_entities = _unpack_gather_result(results[0], ([], {}))
        elif run_relates:
            fact_strings_scored, rel_entities = await search_relates_edges(
                self._vector, query_vector, rel_top_k, ctx=ctx
            )

        fact_cap = max(12, max_facts_out) if "max_facts_out" in kwargs else 12
        fact_strings = filter_facts_by_relevance(fact_strings_scored, max_facts=fact_cap)

        use_entity_cypher = "entity_cypher" in plan
        use_entity_fulltext = "entity_fulltext" in plan
        if use_entity_cypher or use_entity_fulltext:
            found_entities, entity_sources = await discover_entities(
                self._graph,
                self._vector,
                llm_kw,
                all_keywords,
                ctx=ctx,
                use_cypher=use_entity_cypher,
                use_fulltext=use_entity_fulltext,
            )
        else:
            found_entities, entity_sources = {}, {}
        for eid, einfo in rel_entities.items():
            if eid not in found_entities:
                found_entities[eid] = einfo
                entity_sources[eid] = "rel_vector"
        for eid, einfo in cypher_entities.items():
            if eid not in found_entities:
                found_entities[eid] = einfo
                entity_sources[eid] = "cypher"

        if is_enumeration_query(query):
            await expand_sibling_entities(
                self._graph,
                found_entities,
                entity_sources,
                ctx=ctx,
            )

        entity_list = list(found_entities.items())[:max_entities]
        attributes = await fetch_entity_attributes(
            self._graph, [eid for eid, _ in entity_list], ctx=ctx
        )
        for eid, einfo in entity_list:
            if eid in attributes:
                einfo["attributes"] = attributes[eid]

        relationship_strings = (
            await expand_relationships(
                self._graph,
                entity_list,
                max_relationships,
                ctx=ctx,
                query_vector=query_vector,
                exclude=set(fact_strings[:max_facts_out]),
            )
            if "expansion" in plan
            else []
        )

        if "chunks" in plan:
            candidate_chunks, _, _ = await retrieve_chunks(
                self._vector,
                self._graph,
                query,
                query_vector,
                llm_kw,
                simple_kw,
                entity_list,
                ctx=ctx,
                vector_top_k=max(15, chunk_top_k),
            )
        else:
            candidate_chunks = {}

        chunk_doc_map = await fetch_chunk_documents(
            self._graph,
            list(candidate_chunks.keys()),
            ctx=ctx,
        )
        one_hop_ids, two_hop_ids = await self._graph_provenance_sets(
            entity_list, set(candidate_chunks.keys()), ctx
        )
        passage_cids, chunk_scores, raw_top_score = self._rerank_and_boost(
            query,
            candidate_chunks,
            chunk_doc_map,
            one_hop_ids,
            two_hop_ids,
            chunk_top_k,
        )
        source_passages = [candidate_chunks[cid] for cid in passage_cids]
        provenance: dict[str, Any] = {
            "entities": [
                {
                    "id": eid,
                    "name": einfo.get("name", ""),
                    "description": einfo.get("description", ""),
                }
                for eid, einfo in entity_list
            ],
            "chunks": [
                {
                    "id": cid,
                    "text": candidate_chunks[cid],
                    "document_path": chunk_doc_map.get(cid, ""),
                    "score": chunk_scores[cid],
                }
                for cid in passage_cids
            ],
            "chunk_scores": chunk_scores,
            "raw_top_score": raw_top_score,
            "one_hop_chunk_ids": sorted(one_hop_ids),
            "two_hop_chunk_ids": sorted(two_hop_ids),
            "facts": list(fact_strings),
            "relationships": list(relationship_strings),
        }
        source_passages = [
            f"[Source: {chunk_doc_map[cid]}]\n{p}" if cid in chunk_doc_map else p
            for p, cid in zip(source_passages, passage_cids)
        ]

        ctx.ensure_budget("MultiPath result assembly")
        raw = assemble_raw_result(
            entity_list,
            relationship_strings,
            fact_strings,
            source_passages,
            detect_question_type(query),
            cypher_results=cypher_facts if cypher_facts else None,
            cypher_question=query if cypher_facts else "",
            max_passages=max_passages_out,
        )
        raw.metadata["provenance"] = provenance
        return raw
