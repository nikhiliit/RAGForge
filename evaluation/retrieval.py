"""Ranked retrieval evaluation."""

from collections.abc import Callable, Hashable

from data_sources.contracts import EvaluationExample, EvidenceReference
from evaluation.contracts import (
    RankingMetrics,
    RetrievalEvaluation,
    RetrievalMetrics,
)
from evaluation.evidence import EvidenceMatcher
from orchestration.contracts import PipelineRunResult, RetrievedDocumentTrace


def _ranking_metrics(
    documents: tuple[RetrievedDocumentTrace, ...],
    relevant_count: int,
    match_indices: Callable[[RetrievedDocumentTrace], frozenset[Hashable]],
) -> RankingMetrics:
    matched: set[Hashable] = set()
    relevant_ranks = []
    for rank, document in enumerate(documents, start=1):
        indices = match_indices(document)
        if indices:
            relevant_ranks.append(rank)
            matched.update(indices)
    return RankingMetrics(
        hit_at_k=float(bool(matched)),
        precision_at_k=len(relevant_ranks) / len(documents) if documents else 0.0,
        recall_at_k=len(matched) / relevant_count if relevant_count else 0.0,
        reciprocal_rank=1.0 / relevant_ranks[0] if relevant_ranks else 0.0,
    )


def _evaluate_documents(
    documents: tuple[RetrievedDocumentTrace, ...],
    evidence: tuple[EvidenceReference, ...],
    matcher: EvidenceMatcher,
) -> RetrievalMetrics:
    matches = {id(document): matcher.match(document, evidence) for document in documents}
    page_count = sum(item.page_number is not None for item in evidence)
    text_count = sum(bool(item.text) for item in evidence)
    document_count = len({item.document_id for item in evidence})

    relevant_positions: list[tuple[int, int]] = []
    cumulative_relevant = 0
    use_text_relevance = bool(text_count)
    for rank, document in enumerate(documents, start=1):
        is_relevant = bool(
            matches[id(document)].text
            if use_text_relevance
            else matches[id(document)].document
        )
        if is_relevant:
            cumulative_relevant += 1
            relevant_positions.append((rank, cumulative_relevant))
    context_precision = (
        sum(relevant / rank for rank, relevant in relevant_positions) / len(relevant_positions)
        if relevant_positions
        else 0.0
    )

    retrieved_context = "\n\n".join(document.content for document in documents)
    supported_context_evidence = {
        index
        for index, reference in enumerate(evidence)
        if (
            reference.text
            and matcher.supports_text(retrieved_context, reference.text)
        )
        or (
            not reference.text
            and any(
                document.document_id == reference.document_id
                for document in documents
            )
        )
    }
    context_recall = (
        len(supported_context_evidence) / len(evidence)
        if evidence
        else None
    )

    return RetrievalMetrics(
        document=_ranking_metrics(
            documents,
            document_count,
            lambda item: frozenset(
                evidence[evidence_index].document_id
                for evidence_index in matches[id(item)].document
            ),
        ),
        page=(
            _ranking_metrics(
                documents,
                page_count,
                lambda item: matches[id(item)].page,
            )
            if page_count
            else None
        ),
        evidence_text=(
            _ranking_metrics(
                documents,
                text_count,
                lambda item: matches[id(item)].text,
            )
            if text_count
            else None
        ),
        retrieved_count=len(documents),
        joint_document_hit_at_k=float(
            bool(document_count)
            and document_count
            == len(
                {
                    evidence[index].document_id
                    for document in documents
                    for index in matches[id(document)].document
                }
            )
        ),
        context_precision=context_precision if evidence else None,
        context_recall=context_recall,
    )


def evaluate_retrieval(
    result: PipelineRunResult,
    example: EvaluationExample,
    *,
    matcher: EvidenceMatcher | None = None,
) -> RetrievalEvaluation:
    matcher = matcher or EvidenceMatcher()
    combined = tuple(
        document
        for trace in (result.initial_retrieval, *result.active_rounds)
        for document in trace.documents
    )
    return RetrievalEvaluation(
        initial=_evaluate_documents(
            result.initial_retrieval.documents,
            example.evidence,
            matcher,
        ),
        combined=_evaluate_documents(combined, example.evidence, matcher),
    )
