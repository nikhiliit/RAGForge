"""Page-linked child documents for PDF tables and embedded images."""

import base64
import binascii
import logging
from io import BytesIO

from ingestion.builders.common import DocumentKind, create_document
from ingestion.builders.vision import visual_description_from_bytes
from ingestion.storage.artifacts import store_binary_artifact, store_text_artifact

logger = logging.getLogger(__name__)

TABLE_KIND = DocumentKind("pdf_table", "table", "pdf_table", "table_html")
OCR_KIND = DocumentKind("pdf_image_ocr", "text", "pdf_embedded_image", "ocr_text")


def pdf_visual_documents(chunks, metadata):
    """Create page-linked child chunks for PDF tables, images, and charts."""
    documents = []
    visual_index = 0
    seen_elements = set()
    for chunk_index, chunk in enumerate(chunks):
        for element in getattr(getattr(chunk, "metadata", None), "orig_elements", None) or []:
            element_metadata = getattr(element, "metadata", None)
            page_number = getattr(element_metadata, "page_number", None)
            element_key = (
                type(element).__name__,
                page_number,
                getattr(element_metadata, "text_as_html", None),
                getattr(element_metadata, "image_base64", None),
            )
            if element_key in seen_elements:
                continue
            seen_elements.add(element_key)
            child_metadata = {
                **metadata,
                "parent_source_id": metadata["source_id"],
                "chunk_index": chunk_index,
                "page_number": page_number,
                "visual_index": visual_index,
            }
            if type(element).__name__ == "Table":
                table_html = getattr(element_metadata, "text_as_html", None)
                if table_html:
                    artifact = store_text_artifact(table_html, metadata["source_id"], "pdf_table")
                    documents.append(
                        create_document(
                            f"PDF table (HTML):\n{table_html}",
                            TABLE_KIND,
                            {**child_metadata, **artifact},
                        )
                    )
            elif type(element).__name__ == "Image":
                payload = getattr(element_metadata, "image_base64", None)
                if not payload:
                    continue
                try:
                    image_bytes = base64.b64decode(payload, validate=True)
                except (binascii.Error, TypeError):
                    logger.warning("Invalid PDF image payload on page %s", page_number)
                    continue
                artifact = store_binary_artifact(
                    image_bytes, metadata["source_id"], "pdf_embedded_image", ".png", "image/png"
                )
                try:
                    import pytesseract
                    from PIL import Image

                    ocr_text = pytesseract.image_to_string(Image.open(BytesIO(image_bytes))).strip()
                except Exception as exc:
                    logger.warning("PDF image OCR failed on page %s: %s", page_number, exc)
                    ocr_text = ""
                if ocr_text:
                    documents.append(
                        create_document(ocr_text, OCR_KIND, {**child_metadata, **artifact})
                    )
                visual = visual_description_from_bytes(
                    image_bytes,
                    "image/png",
                    {
                        **child_metadata,
                        "content_type": "pdf_visual",
                        "artifact_kind": "pdf_embedded_image",
                        **artifact,
                    },
                )
                if visual:
                    documents.append(visual)
                visual_index += 1
    return documents
