"""Tool: download a job posting web page and return its readable text."""

import re
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from ..config import HTTP_TIMEOUT_SECONDS, MAX_POSTING_CHARS

USER_AGENT = "Mozilla/5.0 (compatible; JobApplicationCoach/0.1; student project)"
NOISE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg"]
MIN_USEFUL_CHARS = 200


def _page_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    text = root.get_text(separator="\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return title, text


def fetch_job_posting(url: str) -> dict:
    """Downloads a job posting from a web page and returns its text.

    Use this when the user gives a link to a job ad. If the user pasted the
    posting text directly, do not call this tool; use the pasted text instead.

    Args:
        url: Full http or https address of the job posting.

    Returns:
        A dict with "status" ("success" or "error"). On success it also has
        "url", "page_title", "text" and "truncated"; on error, "error_message".
    """
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"status": "error", "error_message": f"Not a valid http(s) URL: {url}"}

    try:
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=HTTP_TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as exc:
        return {
            "status": "error",
            "error_message": f"Could not download the posting ({exc}). Ask the user to paste the posting text instead.",
        }

    if "html" not in response.headers.get("Content-Type", "html").lower():
        return {"status": "error", "error_message": "The URL is not a web page. Ask the user to paste the posting text."}

    title, text = _page_text(response.text)
    if len(text) < MIN_USEFUL_CHARS:
        return {
            "status": "error",
            "error_message": "The page had almost no readable text (it may need a login or JavaScript). "
            "Ask the user to paste the posting text instead.",
        }

    truncated = len(text) > MAX_POSTING_CHARS
    return {
        "status": "success",
        "url": url,
        "page_title": title,
        "text": text[:MAX_POSTING_CHARS],
        "truncated": truncated,
    }
