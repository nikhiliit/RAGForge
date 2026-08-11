"""Run isolated counterfactual context-utilisation diagnostics."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from langchain_core.documents import Document

from evaluation.context_utilisation import (
    CounterfactualCase,
    run_counterfactual_suite,
)
from generation.agent import generate_answer
from models.llm import get_llm
from models.runtime import get_runtime_profile
from prompt_router import PromptRouteContext


def load_cases(path: str | Path) -> tuple[CounterfactualCase, ...]:
    cases = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                cases.append(CounterfactualCase(**row))
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid counterfactual fixture at line {line_number}") from exc
    return tuple(cases)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--dataset-id", default="counterfactual")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    runtime = get_runtime_profile(os.getenv("RAG_PROFILE", "local_chroma_qwen"))
    generator = get_llm(profile=runtime)
    judge = get_llm(profile=runtime, role="judge")
    route_context = PromptRouteContext(dataset_id=args.dataset_id)

    def generate(question: str, context: str) -> str:
        return generate_answer(
            question,
            [
                Document(
                    page_content=context,
                    metadata={
                        "document_id": "controlled-fixture",
                        "chunk_id": "counterfactual-1",
                        "source": "controlled-fixture",
                    },
                )
            ],
            llm=generator,
            enable_active_retrieval=False,
            prompt_context=route_context,
        ).answer

    results = run_counterfactual_suite(
        load_cases(args.fixture),
        generate,
        judge,
        dataset_id=args.dataset_id,
    )
    payload = json.dumps([asdict(result) for result in results], indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
