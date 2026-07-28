"""Single source of truth for the file-extension taxonomy used to route ingestion.

Every extension set that ``ingest.py`` dispatches on, and every extension
``partition.py`` will accept, is defined here so "what happens to a .xlsx
file" has one place to look instead of two.
"""

PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".bmp", ".heic", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
AUDIO_EXTENSIONS = {".aac", ".m4a", ".mp3", ".ogg", ".wav", ".webm"}
VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".webm"}
SPREADSHEETS = {".csv", ".tsv", ".xlsx"}
CODE = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".cxx",
    ".go",
    ".java",
    ".js",
    ".php",
    ".py",
    ".rb",
    ".swift",
    ".ts",
}
PLAIN_TEXT = {".log", ".md", ".org", ".rst", ".text", ".txt"}
ARCHIVES = {".tar", ".tgz", ".zip"}

# These are the local formats intentionally covered by this ingestion entry
# point. Unstructured's auto-partitioner may support additional types, but an
# explicit set gives callers a clear, predictable upload contract.
SUPPORTED_EXTENSIONS = {
    *PDF_EXTENSIONS,
    *IMAGE_EXTENSIONS,
    *AUDIO_EXTENSIONS,
    *VIDEO_EXTENSIONS,
    *SPREADSHEETS,
    *CODE,
    *ARCHIVES,
    ".doc",
    ".docx",
    ".eml",
    ".epub",
    ".htm",
    ".html",
    ".log",
    ".md",
    ".msg",
    ".odt",
    ".org",
    ".ppt",
    ".pptx",
    ".rst",
    ".rtf",
    ".text",
    ".txt",
    ".xml",
    ".xls",
}


def supported_extensions():
    """Return the allowed local file extensions in a stable order."""
    return tuple(sorted(SUPPORTED_EXTENSIONS))
