"""Header/body/attachment documents for EML and Outlook MSG messages."""

import logging
from email import policy
from email.parser import BytesParser
from pathlib import Path

from ingestion.builders.common import DocumentKind, create_document
from settings import IngestionSettings

logger = logging.getLogger(__name__)

EMAIL_KIND = DocumentKind("email", "text", "email_message", "raw_text")


def _email_document(title, headers, body_text, metadata):
    text = (
        f"# {title}\n"
        + "\n".join(f"{key}: {value}" for key, value in headers.items())
        + f"\n\n{body_text}"
    )
    header_metadata = {f"email_{key.lower()}": value for key, value in headers.items()}
    return create_document(text, EMAIL_KIND, {**metadata, **header_metadata})


def _unique_attachment_path(directory, filename):
    """Never let two same-named attachments in one message clobber each other."""
    target = directory / filename
    if not target.exists():
        return target
    stem, suffix = Path(filename).stem, Path(filename).suffix
    index = 1
    while True:
        candidate = directory / f"{stem}-{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def email_documents(path, metadata, attachment_dir, settings=None):
    """Parse EML headers/body and materialise safe attachments for recursion."""
    settings = settings or IngestionSettings.from_env()
    with Path(path).open("rb") as handle:
        message = BytesParser(policy=policy.default).parse(handle)
    headers = {key: str(message.get(key, "")) for key in ("Subject", "From", "To", "Cc", "Date")}
    body = message.get_body(preferencelist=("plain", "html"))
    body_text = body.get_content() if body else ""
    document = _email_document("Email", headers, body_text, metadata)
    attachment_dir = Path(attachment_dir)
    attachment_dir.mkdir(parents=True, exist_ok=True)
    attachments = []
    total_bytes = 0
    for index, part in enumerate(message.iter_attachments()):
        if len(attachments) >= settings.max_email_attachments:
            logger.warning("Email attachment count limit reached")
            break
        filename = Path(part.get_filename() or f"attachment-{index}").name
        payload = part.get_payload(decode=True)
        if not isinstance(payload, bytes) or not payload:
            continue
        total_bytes += len(payload)
        if total_bytes > settings.max_email_attachment_bytes:
            logger.warning("Email attachment size limit reached")
            break
        target = _unique_attachment_path(attachment_dir, filename)
        target.write_bytes(payload)
        attachments.append(target)
    return [document], attachments


def msg_documents(path, metadata, attachment_dir, settings=None):
    """Extract Outlook MSG headers, body, and attachments with extract-msg."""
    settings = settings or IngestionSettings.from_env()
    import extract_msg

    message = extract_msg.Message(str(path))
    headers = {
        "Subject": message.subject or "",
        "From": message.sender or "",
        "To": message.to or "",
        "Cc": message.cc or "",
        "Date": str(message.date or ""),
    }
    document = _email_document("Outlook Email", headers, message.body or "", metadata)
    attachment_dir = Path(attachment_dir)
    attachment_dir.mkdir(parents=True, exist_ok=True)
    attachments = []
    total_bytes = 0
    for attachment in message.attachments:
        if len(attachments) >= settings.max_email_attachments:
            logger.warning("Email attachment count limit reached")
            break
        data = attachment.data
        if isinstance(data, bytes):
            total_bytes += len(data)
        if total_bytes > settings.max_email_attachment_bytes:
            logger.warning("Email attachment size limit reached")
            break
        get_filename = getattr(attachment, "getFilename", None)
        filename_value = get_filename() if callable(get_filename) else "attachment"
        filename = Path(str(filename_value or "attachment")).name
        target = _unique_attachment_path(attachment_dir, filename)
        attachment.save(customPath=str(attachment_dir), customFilename=target.name)
        attachments.append(target)
    message.close()
    return [document], attachments
