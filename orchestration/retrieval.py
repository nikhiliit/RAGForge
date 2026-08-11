"""Configurable retrieval and post-processing."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from langchain_core.documents import Document

from ingestion.storage.vectors import get_retriever
from orchestration.contracts import (
    MergeMethod,
    PipelineConfig,
    QueryPlan,
    RetrievalTrace,
    RetrievedDocumentTrace,
    SearchMethod,
)
from prompt_router import PromptRouteContext
from rag_types.retrieval import retrieve_all
from retrieval.fusion import document_key, reciprocal_rank_fusion
from retrieval.hybrid import get_hybrid_retriever
from retrieval.rerank import rerank


@dataclass(frozen=True)
class RetrievalOptions:
    collection_name: str
    profile: Any = None
    retrieval_k: int = 10
    candidate_k: int = 30
    generation_top_n: int = 8
    rerank_backend: str | None = None
    rerank_model: str | None = None
    metadata_filter: dict[str, Any] | None = None


class RetrievalPipeline:
    def __init__(
        self,
        config: PipelineConfig,
        options: RetrievalOptions,
        *,
        llm: Any = None,
        embedding_model: Any = None,
        prompt_context: PromptRouteContext | None = None,
    ) -> None:
        self.config = config
        self.options = options
        self.llm = llm
        self.embedding_model = embedding_model
        self.prompt_context = prompt_context or PromptRouteContext()
        self._retriever_instance = None

    def retrieve_plan(
        self,
        plan: QueryPlan,
        *,
        round_index: int = 0,
    ) -> tuple[list[Document], RetrievalTrace]:
        started = perf_counter()
        retriever = self._retriever()
        ranked_lists = [
            list(documents) for documents in retrieve_all(retriever, plan.retrieval_queries)
        ]
        documents = self._merge(ranked_lists, plan.merge_method)
        documents = documents[: self.options.candidate_k]

        if self.config.refine:
            from retrieval.refine import refine

            documents = list(
                refine(
                    documents,
                    plan.original_question,
                    llm=self.llm,
                    embedding_model=self.embedding_model,
                    prompt_context=self.prompt_context,
                )
            )
        if self.config.rerank:
            documents = list(
                rerank(
                    documents,
                    plan.original_question,
                    top_n=self.options.generation_top_n,
                    model=self.options.rerank_model,
                    backend=self.options.rerank_backend,
                )
            )

        documents = documents[: self.options.generation_top_n]
        trace = RetrievalTrace(
            queries=plan.retrieval_queries,
            documents=self._trace_documents(documents),
            latency_seconds=perf_counter() - started,
            round_index=round_index,
        )
        return documents, trace

    def retrieve_follow_up(
        self,
        query: str,
        *,
        round_index: int,
    ) -> tuple[list[Document], RetrievalTrace]:
        plan = QueryPlan(query, (query,), MergeMethod.SINGLE)
        return self.retrieve_plan(plan, round_index=round_index)

    def _retriever(self):
        if self._retriever_instance is not None:
            return self._retriever_instance
        kwargs = {
            "collection_name": self.options.collection_name,
            "k": self.options.retrieval_k,
            "embedding_model": self.embedding_model,
            "metadata_filter": self.options.metadata_filter,
            "profile": self.options.profile,
        }
        if self.config.search_method is SearchMethod.HYBRID:
            self._retriever_instance = get_hybrid_retriever(**kwargs)
        else:
            self._retriever_instance = get_retriever(**kwargs)
        return self._retriever_instance

    @staticmethod
    def _merge(
        ranked_lists: list[list[Document]],
        method: MergeMethod,
    ) -> list[Document]:
        if not ranked_lists:
            return []
        if method is MergeMethod.RRF:
            return reciprocal_rank_fusion(ranked_lists)
        if method is MergeMethod.SINGLE:
            return ranked_lists[0]

        seen = set()
        documents = []
        for ranked in ranked_lists:
            for document in ranked:
                key = document_key(document)
                if key in seen:
                    continue
                seen.add(key)
                documents.append(document)
        return documents

    @staticmethod
    def _trace_documents(
        documents: list[Document],
    ) -> tuple[RetrievedDocumentTrace, ...]:
        traces = []
        for rank, document in enumerate(documents, start=1):
            metadata = dict(document.metadata)
            source = str(
                metadata.get("document_id")
                or metadata.get("document_key")
                or metadata.get("source_id")
                or metadata.get("source")
                or "unknown"
            )
            chunk = str(metadata.get("chunk_id") or metadata.get("chunk_index") or rank)
            traces.append(
                RetrievedDocumentTrace(
                    document_id=source,
                    chunk_id=chunk,
                    rank=rank,
                    content=document.page_content,
                    page_number=metadata.get("page_number"),
                    relevance_score=metadata.get("relevance_score"),
                    metadata=metadata,
                )
            )
        return tuple(traces)
