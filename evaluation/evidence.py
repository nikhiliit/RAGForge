"""Evidence matching at document, page, and text levels."""

import re
from dataclasses import dataclass

from data_sources.contracts import EvidenceReference
from orchestration.contracts import RetrievedDocumentTrace

_TOKEN_PATTERN = re.compile(r"\w+")


@dataclass(frozen=True)
class EvidenceMatches:
    document: frozenset[int]
    page: frozenset[int]
    text: frozenset[int]


class EvidenceMatcher:
    def __init__(self, text_recall_threshold: float = 0.6) -> None:
        if not 0.0 <= text_recall_threshold <= 1.0:
            raise ValueError("text_recall_threshold must be between 0 and 1")
        self.text_recall_threshold = text_recall_threshold

    def match(
        self,
        document: RetrievedDocumentTrace,
        evidence: tuple[EvidenceReference, ...],
    ) -> EvidenceMatches:
        document_matches = set()
        page_matches = set()
        text_matches = set()
        for index, reference in enumerate(evidence):
            if document.document_id != reference.document_id:
                continue
            document_matches.add(index)
            if reference.page_number is not None and (
                document.page_number == reference.page_number
            ):
                page_matches.add(index)
            if reference.text and self._text_matches(document.content, reference.text):
                text_matches.add(index)
        return EvidenceMatches(
            document=frozenset(document_matches),
            page=frozenset(page_matches),
            text=frozenset(text_matches),
        )

    def _text_matches(self, content: str, evidence_text: str) -> bool:
        content_normalized = self._normalize(content)
        evidence_normalized = self._normalize(evidence_text)
        if not evidence_normalized:
            return False
        if evidence_normalized in content_normalized:
            return True
        content_tokens = set(_TOKEN_PATTERN.findall(content_normalized))
        evidence_tokens = set(_TOKEN_PATTERN.findall(evidence_normalized))
        if not evidence_tokens:
            return False
        recall = len(content_tokens & evidence_tokens) / len(evidence_tokens)
        return recall >= self.text_recall_threshold

    def supports_text(self, content: str, evidence_text: str) -> bool:
        """Return whether content supports an evidence sentence.

        This public wrapper lets context-level metrics evaluate the union of
        retrieved chunks without duplicating the matcher policy.
        """
        return self._text_matches(content, evidence_text)

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join(value.casefold().split())
