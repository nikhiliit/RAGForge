"""Deterministic prompt resolution without benchmark-label leakage."""

from prompt_router.catalog import (
    BASELINE_GENERATION_SYSTEM,
    BASELINE_GENERATION_USER,
    EVALUATOR_SYSTEM,
    EVALUATOR_TEMPLATES,
    GENERATION_ADDENDA,
    GENERATION_USER,
    GROUNDING_POLICY,
    OUTPUTS,
    QUERY_SUFFIXES,
    TASK_TEMPLATES,
    make_spec,
)
from prompt_router.contracts import (
    PromptRole,
    PromptRouteContext,
    PromptTask,
    ResolvedPrompt,
)

_EVALUATOR_TASKS = {
    PromptTask.FAITHFULNESS_CLAIMS,
    PromptTask.FAITHFULNESS_VERIFY,
    PromptTask.ANSWER_RELEVANCE,
    PromptTask.ANSWER_CORRECTNESS,
    PromptTask.CONTEXT_RECALL,
    PromptTask.CONTEXT_PRECISION,
    PromptTask.CITATION_SUPPORT,
    PromptTask.CONTEXT_UTILISATION,
    PromptTask.COUNTERFACTUAL_UTILISATION,
}


class PromptRouter:
    """Resolve immutable prompt specs from safe task metadata."""

    def resolve(
        self,
        task: PromptTask | str,
        context: PromptRouteContext | None = None,
    ) -> ResolvedPrompt:
        task = PromptTask(task)
        context = context or PromptRouteContext()
        profile = context.profile
        if task is PromptTask.GENERATION:
            generation_profile = profile if profile in OUTPUTS else "general"
            return ResolvedPrompt(
                spec=make_spec(
                    f"{generation_profile}.generation.grounded",
                    task.value,
                    GENERATION_USER,
                    system_template=(GROUNDING_POLICY + GENERATION_ADDENDA[generation_profile]),
                    version="2.0.0",
                ),
                role=PromptRole.GENERATOR,
                task=task,
                route=f"{profile}:generation",
                output_instruction=OUTPUTS[generation_profile],
            )
        if task is PromptTask.GENERATION_BASELINE:
            return ResolvedPrompt(
                spec=make_spec(
                    f"{profile}.generation.context_ablation",
                    task.value,
                    BASELINE_GENERATION_USER,
                    system_template=BASELINE_GENERATION_SYSTEM,
                    version="1.0.0",
                ),
                role=PromptRole.GENERATOR,
                task=task,
                route=f"{profile}:generation_baseline",
            )
        if task in _EVALUATOR_TASKS:
            template = EVALUATOR_TEMPLATES[task.value]
            return ResolvedPrompt(
                spec=make_spec(
                    f"evaluator.{task.value}",
                    task.value,
                    template,
                    system_template=EVALUATOR_SYSTEM,
                    version="1.0.0",
                ),
                role=PromptRole.EVALUATOR,
                task=task,
                route=f"evaluator:{task.value}",
            )
        try:
            base = TASK_TEMPLATES[task.value]
        except KeyError as exc:
            raise KeyError(f"No prompt route for task '{task.value}'") from exc
        suffix = QUERY_SUFFIXES.get(profile, QUERY_SUFFIXES["general"])
        role = (
            PromptRole.REFINER
            if task in {PromptTask.REFINE_FILTER, PromptTask.REFINE_EXTRACT}
            else PromptRole.RETRIEVER
        )
        return ResolvedPrompt(
            spec=make_spec(
                f"{profile}.{task.value}",
                task.value,
                base + suffix,
                version="2.0.0",
            ),
            role=role,
            task=task,
            route=f"{profile}:{task.value}",
        )

    def manifest(
        self,
        context: PromptRouteContext,
        tasks: tuple[PromptTask | str, ...],
    ) -> dict[str, dict[str, str]]:
        return {
            PromptTask(task).value: self.resolve(task, context).manifest_entry() for task in tasks
        }


DEFAULT_PROMPT_ROUTER = PromptRouter()


def resolve_prompt(
    task: PromptTask | str,
    context: PromptRouteContext | None = None,
) -> ResolvedPrompt:
    return DEFAULT_PROMPT_ROUTER.resolve(task, context)
