"""Typed contracts for deterministic prompt routing."""

from dataclasses import dataclass
from enum import StrEnum

from prompting.spec import PromptSpec


class PromptRole(StrEnum):
    GENERATOR = "generator"
    RETRIEVER = "retriever"
    REFINER = "refiner"
    EVALUATOR = "evaluator"


class PromptTask(StrEnum):
    GENERATION = "generation"
    GENERATION_BASELINE = "generation_baseline"
    HYDE = "hyde"
    MULTI_QUERY = "multi_query"
    DECOMPOSITION = "decomposition"
    STEP_BACK = "step_back"
    REFINE_FILTER = "refine_filter"
    REFINE_EXTRACT = "refine_extract"
    FAITHFULNESS_CLAIMS = "faithfulness_claims"
    FAITHFULNESS_VERIFY = "faithfulness_verify"
    ANSWER_RELEVANCE = "answer_relevance"
    ANSWER_CORRECTNESS = "answer_correctness"
    CONTEXT_RECALL = "context_recall"
    CONTEXT_PRECISION = "context_precision"
    CITATION_SUPPORT = "citation_support"
    CONTEXT_UTILISATION = "context_utilisation"
    COUNTERFACTUAL_UTILISATION = "counterfactual_utilisation"


@dataclass(frozen=True)
class PromptRouteContext:
    """Stable information that may influence a prompt without exposing labels."""

    dataset_id: str = "general"
    layer: str = "general"
    answer_type: str | None = None

    @property
    def profile(self) -> str:
        aliases = {
            "beir-scifact": "scifact",
            "kilt-nq": "kilt_nq",
            "2wikimultihopqa": "twowiki",
            "finqa": "finqa",
        }
        dataset_profile = aliases.get(self.dataset_id.casefold())
        if dataset_profile is not None:
            return dataset_profile
        layer = self.layer.casefold().replace("-", "_")
        return (
            layer if layer in {"retrieval", "single_hop", "multi_hop", "numerical"} else "general"
        )


@dataclass(frozen=True)
class ResolvedPrompt:
    spec: PromptSpec
    role: PromptRole
    task: PromptTask
    route: str
    output_instruction: str | None = None

    def manifest_entry(self) -> dict[str, str]:
        return {
            **self.spec.manifest_entry(),
            "role": self.role.value,
            "route": self.route,
        }
