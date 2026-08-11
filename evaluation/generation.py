"""Metric-specific, auditable generation and evidence evaluation."""

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, Field

from data_sources.contracts import EvaluationExample
from evaluation.benchmark import extract_answer
from evaluation.contracts import ClaimAudit, GenerationMetrics
from evaluation.gates import GenerationGatePolicy, evaluate_gate
from orchestration.contracts import RetrievedDocumentTrace
from prompt_router import PromptRouteContext, resolve_prompt
from rag_types.structured import invoke_structured


class AtomicClaim(BaseModel):
    claim_id: str
    text: str


class AtomicClaimsOutput(BaseModel):
    claims: list[AtomicClaim]


class ClaimVerdict(BaseModel):
    claim_id: str
    verdict: Literal["supported", "contradicted", "not_enough_evidence"]
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class ClaimVerificationOutput(BaseModel):
    claims: list[ClaimVerdict]


class RelevanceJudgeOutput(BaseModel):
    score: int = Field(ge=1, le=5)
    verdict: Literal["pass", "fail"]
    reason: str


class CorrectnessJudgeOutput(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class ChunkVerdict(BaseModel):
    chunk_id: str
    relevant: bool
    reason: str = ""


class ContextPrecisionOutput(BaseModel):
    chunks: list[ChunkVerdict]


class CitationClaimOutput(BaseModel):
    claim_id: str
    supported_citation_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class CitationSupportOutput(BaseModel):
    claims: list[CitationClaimOutput]


class UtilisationOutput(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    verdict: Literal["used", "not_used", "inconclusive"]
    reason: str


def _get(result: Any, field: str) -> Any:
    return result.get(field) if isinstance(result, Mapping) else getattr(result, field)


def _prompt(
    task: str,
    route_context: PromptRouteContext,
    **variables: Any,
) -> str:
    route = resolve_prompt(task, route_context)
    system = route.spec.system_template or ""
    return f"SYSTEM\n{system}\n\nUSER\n{route.spec.render_user(**variables)}"


def _context_payload(
    context: Sequence[RetrievedDocumentTrace | str],
) -> tuple[str, tuple[str, ...]]:
    records = []
    chunk_ids = []
    for index, item in enumerate(context, start=1):
        if isinstance(item, str):
            document_id = "unknown"
            chunk_id = str(index)
            content = item
            rank = index
        else:
            document_id = item.document_id
            chunk_id = item.chunk_id
            content = item.content
            rank = item.rank
        chunk_ids.append(chunk_id)
        records.append(
            {
                "document_id": document_id,
                "chunk_id": chunk_id,
                "rank": rank,
                "content": content,
            }
        )
    return json.dumps(records, ensure_ascii=False), tuple(chunk_ids)


def _citations(prediction: str) -> tuple[str, ...]:
    try:
        payload = json.loads(prediction)
    except (TypeError, json.JSONDecodeError):
        return ()
    if not isinstance(payload, Mapping):
        return ()
    values = payload.get("citations") or ()
    return tuple(
        str(item["chunk_id"])
        for item in values
        if isinstance(item, Mapping) and item.get("chunk_id") is not None
    )


def _claims(
    judge: Any,
    answer: str,
    route_context: PromptRouteContext,
) -> tuple[AtomicClaim, ...]:
    result = invoke_structured(
        judge,
        AtomicClaimsOutput,
        _prompt(
            "faithfulness_claims",
            route_context,
            answer=answer,
        ),
    )
    return tuple(_get(result, "claims"))


def _claim_json(claims: Sequence[AtomicClaim]) -> str:
    return json.dumps(
        [
            {
                "claim_id": _get(claim, "claim_id"),
                "text": _get(claim, "text"),
            }
            for claim in claims
        ],
        ensure_ascii=False,
    )


def _verification_map(result: Any) -> dict[str, Any]:
    return {str(_get(item, "claim_id")): item for item in _get(result, "claims")}


def evaluate_generation(
    prediction: str,
    example: EvaluationExample,
    *,
    benchmark: str | None = None,
    context: Sequence[RetrievedDocumentTrace | str] = (),
    judge: Any = None,
    baseline_answer: str | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> GenerationMetrics:
    """Evaluate every required generation dimension with independent rubrics."""
    if judge is None:
        return GenerationMetrics(
            evaluation_complete=False,
            gate_passed=False,
            gate_failures=("generation_judge_missing",),
        )
    route_context = PromptRouteContext(
        dataset_id=benchmark or "general",
        answer_type=example.answer_type,
    )
    answer = extract_answer(prediction)
    context_json, available_chunk_ids = _context_payload(context)
    claims = _claims(judge, answer, route_context)
    claims_json = _claim_json(claims)

    verified = invoke_structured(
        judge,
        ClaimVerificationOutput,
        _prompt(
            "faithfulness_verify",
            route_context,
            claims=claims_json,
            context=context_json,
        ),
    )
    verification = _verification_map(verified)

    relevance = invoke_structured(
        judge,
        RelevanceJudgeOutput,
        _prompt(
            "answer_relevance",
            route_context,
            question=example.question,
            answer=answer,
        ),
    )
    correctness = invoke_structured(
        judge,
        CorrectnessJudgeOutput,
        _prompt(
            "answer_correctness",
            route_context,
            question=example.question,
            answer=answer,
            references=json.dumps(example.answers, ensure_ascii=False),
        ),
    )
    chunk_precision = invoke_structured(
        judge,
        ContextPrecisionOutput,
        _prompt(
            "context_precision",
            route_context,
            question=example.question,
            context=context_json,
        ),
    )

    reference_claims = _claims(
        judge,
        " | ".join(example.answers),
        route_context,
    )
    reference_verified = invoke_structured(
        judge,
        ClaimVerificationOutput,
        _prompt(
            "context_recall",
            route_context,
            claims=_claim_json(reference_claims),
            context=context_json,
        ),
    )
    reference_verification = _verification_map(reference_verified)

    cited_ids = _citations(prediction)
    citation_result = invoke_structured(
        judge,
        CitationSupportOutput,
        _prompt(
            "citation_support",
            route_context,
            claims=claims_json,
            citations=json.dumps(cited_ids),
            context=context_json,
        ),
    )
    citation_by_claim = {
        str(_get(item, "claim_id")): tuple(
            str(value) for value in _get(item, "supported_citation_ids")
        )
        for item in _get(citation_result, "claims")
    }

    supported = 0
    contradicted = 0
    unsupported = 0
    audits = []
    for claim in claims:
        claim_id = str(_get(claim, "claim_id"))
        verdict = verification.get(claim_id)
        raw_verdict = (
            str(_get(verdict, "verdict")) if verdict is not None else "not_enough_evidence"
        )
        evidence_chunk_ids = (
            tuple(str(item) for item in _get(verdict, "evidence_chunk_ids"))
            if verdict is not None
            else ()
        )
        if raw_verdict == "supported" and not any(
            chunk_id in available_chunk_ids for chunk_id in evidence_chunk_ids
        ):
            raw_verdict = "not_enough_evidence"
        verdict_name = cast(
            Literal[
                "supported",
                "contradicted",
                "not_enough_evidence",
            ],
            (
                raw_verdict
                if raw_verdict in {"supported", "contradicted", "not_enough_evidence"}
                else "not_enough_evidence"
            ),
        )
        supported += int(verdict_name == "supported")
        contradicted += int(verdict_name == "contradicted")
        unsupported += int(verdict_name == "not_enough_evidence")
        audits.append(
            ClaimAudit(
                claim_id=claim_id,
                text=str(_get(claim, "text")),
                verdict=verdict_name,
                evidence_chunk_ids=evidence_chunk_ids,
                cited_chunk_ids=citation_by_claim.get(claim_id, ()),
                reason=(
                    str(_get(verdict, "reason"))
                    if verdict is not None
                    else "No evaluator verdict returned."
                ),
            )
        )

    faithfulness = supported / len(claims) if claims else float(bool(answer))
    relevant_chunk_ids = {
        str(_get(item, "chunk_id"))
        for item in _get(chunk_precision, "chunks")
        if bool(_get(item, "relevant")) and str(_get(item, "chunk_id")) in available_chunk_ids
    }
    semantic_context_precision = (
        len(relevant_chunk_ids) / len(set(available_chunk_ids)) if available_chunk_ids else 0.0
    )
    recalled_reference_claims = sum(
        _get(item, "verdict") == "supported"
        and any(
            str(chunk_id) in available_chunk_ids for chunk_id in _get(item, "evidence_chunk_ids")
        )
        for item in reference_verification.values()
    )
    semantic_context_recall = (
        recalled_reference_claims / len(reference_claims) if reference_claims else 1.0
    )
    valid_citations = sum(chunk_id in available_chunk_ids for chunk_id in cited_ids)
    citation_validity = valid_citations / len(cited_ids) if cited_ids else 0.0
    supported_citations = {
        chunk_id
        for values in citation_by_claim.values()
        for chunk_id in values
        if chunk_id in cited_ids and chunk_id in available_chunk_ids
    }
    citation_precision = len(supported_citations) / len(cited_ids) if cited_ids else 0.0
    cited_and_available = set(cited_ids) & set(available_chunk_ids)
    covered_claims = sum(
        bool(set(citation_by_claim.get(str(_get(claim, "claim_id")), ())) & cited_and_available)
        for claim in claims
    )
    citation_coverage = covered_claims / len(claims) if claims else 0.0

    utilisation_score = None
    utilisation_verdict = None
    if baseline_answer is not None:
        utilisation = invoke_structured(
            judge,
            UtilisationOutput,
            _prompt(
                "context_utilisation",
                route_context,
                question=example.question,
                answer=answer,
                baseline_answer=baseline_answer,
            ),
        )
        utilisation_score = float(_get(utilisation, "score"))
        utilisation_verdict = str(_get(utilisation, "verdict"))

    policy = GenerationGatePolicy(**dict(thresholds or {}))
    values = {
        "faithfulness": faithfulness,
        "answer_relevance": (float(_get(relevance, "score")) - 1.0) / 4.0,
        "citation_validity": citation_validity,
        "citation_coverage": citation_coverage,
        "semantic_context_recall": semantic_context_recall,
    }
    failures = evaluate_gate(
        values,
        policy,
        context_utilisation_present=baseline_answer is not None,
    )

    return GenerationMetrics(
        faithfulness=faithfulness,
        answer_relevance=values["answer_relevance"],
        answer_correctness=float(_get(correctness, "score")),
        claim_count=len(claims),
        supported_claim_count=supported,
        contradicted_claim_count=contradicted,
        unsupported_claim_count=unsupported,
        citation_validity=citation_validity,
        citation_precision=citation_precision,
        citation_coverage=citation_coverage,
        semantic_context_precision=semantic_context_precision,
        semantic_context_recall=semantic_context_recall,
        context_utilisation=utilisation_score,
        context_utilisation_verdict=utilisation_verdict,
        evaluation_complete=baseline_answer is not None,
        gate_passed=not failures,
        gate_failures=failures,
        claim_audit=tuple(audits),
    )
