import pytest
import requests

from job_coach.tools import fetch_job_posting

POSTING_HTML = """
<html><head><title>ML Engineer - Acme</title><script>var tracking = 1;</script></head>
<body>
<nav>Home | Jobs | Login</nav>
<main>
<h1>Machine Learning Engineer</h1>
<p>We are looking for an engineer to build and deploy machine learning models.</p>
<ul><li>Strong Python</li><li>Experience with Docker</li><li>Good English</li></ul>
<p>You will work with product managers and data scientists on forecasting systems.</p>
</main>
<footer>Copyright Acme</footer>
</body></html>
"""


class FakeResponse:
    def __init__(self, text, status=200, content_type="text/html; charset=utf-8"):
        self.text = text
        self.status_code = status
        self.headers = {"Content-Type": content_type}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


@pytest.fixture
def fake_get(monkeypatch):
    def install(response=None, error=None):
        def get(url, **kwargs):
            if error:
                raise error
            return response

        monkeypatch.setattr("job_coach.tools.web.requests.get", get)

    return install


def test_extracts_main_text_without_noise(fake_get):
    fake_get(FakeResponse(POSTING_HTML))
    result = fetch_job_posting("https://example.com/jobs/1")
    assert result["status"] == "success"
    assert result["page_title"] == "ML Engineer - Acme"
    assert "Strong Python" in result["text"]
    assert "tracking" not in result["text"]
    assert "Login" not in result["text"]
    assert "Copyright" not in result["text"]


@pytest.mark.parametrize("url", ["ftp://example.com/job", "not a url", "example.com/job"])
def test_rejects_invalid_urls(url):
    result = fetch_job_posting(url)
    assert result["status"] == "error"
    assert "valid" in result["error_message"]


def test_network_error_asks_for_pasted_text(fake_get):
    fake_get(error=requests.ConnectionError("no connection"))
    result = fetch_job_posting("https://example.com/jobs/1")
    assert result["status"] == "error"
    assert "paste" in result["error_message"]


def test_http_error(fake_get):
    fake_get(FakeResponse("Forbidden", status=403))
    result = fetch_job_posting("https://example.com/jobs/1")
    assert result["status"] == "error"


def test_page_with_too_little_text(fake_get):
    fake_get(FakeResponse("<html><body><p>Please log in</p></body></html>"))
    result = fetch_job_posting("https://example.com/jobs/1")
    assert result["status"] == "error"
    assert "paste" in result["error_message"]


def test_non_html_content(fake_get):
    fake_get(FakeResponse("%PDF-1.7", content_type="application/pdf"))
    result = fetch_job_posting("https://example.com/job.pdf")
    assert result["status"] == "error"
