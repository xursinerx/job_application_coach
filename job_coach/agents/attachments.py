"""Callback: save files attached to the chat message and show the model their path instead.

In adk web a CV or posting can be attached to the message. ADK's LiteLLM adapter
would then try to upload the file to the model server's /files endpoint, which
Lehmus does not have (the run fails with a 404), and the intake agents can only
read files by path anyway. So before the model is called, each attached document
is saved under samples/private/uploads/ (git-ignored) and replaced in the request
with a line naming the saved path.
"""

import hashlib
import os
import re
import tempfile
from pathlib import Path

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from ..config import UPLOADS_DIR

EXTENSIONS = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/msword": ".doc",
    "text/plain": ".txt",
    "text/markdown": ".md",
}


def _is_document(mime_type: str | None) -> bool:
    # images, audio and video are left as they are: the model can take them inline
    return not (mime_type or "").startswith(("image/", "audio/", "video/"))


def save_attachment(blob: types.Blob) -> Path:
    """Saves the attached file once and returns its path. The same file always gets the same path."""
    data = blob.data or b""
    name = Path(blob.display_name or "attachment").name
    suffix = Path(name).suffix.lower() or EXTENSIONS.get(blob.mime_type or "", ".bin")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem).strip("_")[:60] or "attachment"
    path = UPLOADS_DIR / f"{stem}_{hashlib.sha256(data).hexdigest()[:8]}{suffix}"
    if not path.exists():
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        # write to a temporary file first: both intake agents may save the same file at once
        fd, tmp = tempfile.mkstemp(dir=UPLOADS_DIR, suffix=".part")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return path


def use_saved_attachments(callback_context: CallbackContext, llm_request: LlmRequest) -> None:
    """Replaces every attached document in the model request with the path it was saved to."""
    for content in llm_request.contents or []:
        parts = content.parts or []
        for i, part in enumerate(parts):
            blob = part.inline_data
            if blob is None or not _is_document(blob.mime_type):
                continue
            name = blob.display_name or "file"
            try:
                path = save_attachment(blob)
                parts[i] = types.Part(text=f"[Attached file {name}, saved at {path}]")
            except OSError as exc:
                parts[i] = types.Part(text=f"[Attached file {name} could not be saved: {exc}]")
    return None
