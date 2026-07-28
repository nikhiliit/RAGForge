"""Vision-captioning helper shared by the PDF, image, and video-frame builders."""

import base64
from pathlib import Path

from ingestion.builders.common import DocumentKind, create_document
from settings import IngestionSettings

VISUAL_KIND = DocumentKind("image_description", "image", "standalone_image", "vision_caption")


def visual_description_from_bytes(image_bytes, mime, metadata, settings=None):
    """Describe image bytes when vision enrichment is enabled."""
    settings = settings or IngestionSettings.from_env()
    if not settings.vision_enabled:
        return None
    image = base64.b64encode(image_bytes).decode()
    from openai import OpenAI

    response = OpenAI().chat.completions.create(
        model=settings.vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Describe this image for retrieval. Include visible text, charts, labels, entities, and key relationships.",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image}"}},
                ],
            }
        ],
    )
    content = response.choices[0].message.content or ""
    return create_document(content, VISUAL_KIND, metadata) if content.strip() else None


def visual_description_document(path, metadata, settings=None):
    settings = settings or IngestionSettings.from_env()
    if not settings.vision_enabled:
        return None
    mime = "image/jpeg" if Path(path).suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return visual_description_from_bytes(Path(path).read_bytes(), mime, metadata, settings)
