"""Fail-open relevance filtering and extraction."""

import math
import re
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import PromptTemplate

from models.embeddings import get_embedding_model
from models.llm import get_llm
from prompt_router import PromptRouteContext, resolve_prompt
from usage import context_callable, record_model_response


def _content(response):
    return getattr(response, "content", response)


class EmbeddingsRedundantFilter:
    def __init__(self, *, embeddings, similarity_threshold=0.95):
        self.embeddings = embeddings
        self.similarity_threshold = similarity_threshold

    def compress_documents(self, documents, query, callbacks=None):
        documents = list(documents)
        if len(documents) < 2:
            return documents
        vectors = self.embeddings.embed_documents([document.page_content for document in documents])
        kept_documents = []
        kept_vectors = []
        for document, vector in zip(documents, vectors, strict=True):
            if any(
                _cosine_similarity(vector, previous) >= self.similarity_threshold
                for previous in kept_vectors
            ):
                continue
            kept_documents.append(document)
            kept_vectors.append(vector)
        return kept_documents


def _cosine_similarity(left, right):
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    return (
        sum(a * b for a, b in zip(left, right, strict=True)) / denominator if denominator else 0.0
    )


class LLMChainFilter:
    def __init__(self, llm, prompt):
        self.llm = llm
        self.prompt = prompt

    def compress_documents(self, documents, query, callbacks=None):
        documents = list(documents)

        def relevant(document):
            response = self.llm.invoke(
                self.prompt.format(
                    question=query,
                    context=document.page_content,
                )
            )
            record_model_response(response)
            return self.prompt.output_parser.parse(_content(response))

        decisions = _parallel_map(relevant, documents)
        return [document for document, keep in zip(documents, decisions, strict=True) if keep]


class LLMChainExtractor:
    def __init__(self, llm, prompt):
        self.llm = llm
        self.prompt = prompt

    def compress_documents(self, documents, query, callbacks=None):
        documents = list(documents)

        def extract(document):
            response = self.llm.invoke(
                self.prompt.format(
                    question=query,
                    context=document.page_content,
                )
            )
            record_model_response(response)
            return self.prompt.output_parser.parse(_content(response))

        contents = _parallel_map(extract, documents)
        extracted = []
        for document, content in zip(documents, contents, strict=True):
            if content:
                extracted.append(document.model_copy(update={"page_content": content}))
        return extracted


def _parallel_map(operation, values, max_workers=8):
    """Apply independent refinement work concurrently while preserving order."""
    values = list(values)
    if not values:
        return []
    operations = [context_callable(lambda value=value: operation(value)) for value in values]
    with ThreadPoolExecutor(max_workers=min(len(values), max_workers)) as executor:
        return list(executor.map(lambda item: item(), operations))


class DocumentCompressorPipeline:
    def __init__(self, transformers):
        self.transformers = transformers

    def compress_documents(self, documents, query, callbacks=None):
        result = list(documents)
        for transformer in self.transformers:
            result = list(transformer.compress_documents(result, query, callbacks=callbacks))
        return result


def _without_thinking(text):
    """Remove Qwen-style reasoning blocks before parsing the final response."""
    return re.sub(r"<think>.*?</think>", "", str(text), flags=re.IGNORECASE | re.DOTALL).strip()


class FailOpenBooleanParser(BaseOutputParser[bool]):
    """Parse the last YES/NO token; retain evidence on malformed output."""

    def parse(self, text):
        decisions = re.findall(r"\b(?:YES|NO)\b", _without_thinking(text), flags=re.IGNORECASE)
        return not decisions or decisions[-1].upper() == "YES"

    @property
    def _type(self):
        return "fail_open_boolean"


class ExtractOrEmptyParser(BaseOutputParser[str]):
    """Convert a final NO_OUTPUT sentinel to an empty extraction."""

    def parse(self, text):
        cleaned = _without_thinking(text)
        final_line = cleaned.splitlines()[-1].strip().upper() if cleaned else ""
        if cleaned.upper() == "NO_OUTPUT" or final_line == "NO_OUTPUT":
            return ""
        return cleaned

    @property
    def _type(self):
        return "extract_or_empty"


class FailOpenRefiner:
    """Guarantee that parser/model failures cannot erase the whole context."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    @property
    def transformers(self):
        return self.pipeline.transformers

    def compress_documents(self, documents, query, callbacks=None):
        documents = list(documents)
        if not documents:
            return []
        try:
            refined = list(self.pipeline.compress_documents(documents, query, callbacks=callbacks))
        except Exception as exc:
            return _fallback_documents(documents, f"exception:{type(exc).__name__}")
        if not refined:
            return _fallback_documents(documents, "all_documents_removed")
        return refined


def _fallback_documents(documents, reason):
    return [
        Document(
            page_content=document.page_content,
            metadata={**document.metadata, "refinement_fallback": reason},
        )
        for document in documents
    ]


def get_refiner(llm=None, embedding_model=None, prompt_context=None):
    llm = llm or get_llm()
    embedding_model = embedding_model or get_embedding_model()
    filter_prompt = PromptTemplate.from_template(
        resolve_prompt(
            "refine_filter",
            prompt_context or PromptRouteContext(),
        ).spec.user_template,
        output_parser=FailOpenBooleanParser(),
    )
    extract_prompt = PromptTemplate.from_template(
        resolve_prompt(
            "refine_extract",
            prompt_context or PromptRouteContext(),
        ).spec.user_template,
        output_parser=ExtractOrEmptyParser(),
    )
    pipeline = DocumentCompressorPipeline(
        transformers=[
            EmbeddingsRedundantFilter(embeddings=embedding_model),
            LLMChainFilter(llm, filter_prompt),
            LLMChainExtractor(llm, extract_prompt),
        ]
    )
    return FailOpenRefiner(pipeline)


def refine(documents, query, llm=None, embedding_model=None, prompt_context=None):
    """D' = Refine(D, q)"""
    refiner = get_refiner(llm, embedding_model, prompt_context)
    return refiner.compress_documents(documents, query)
