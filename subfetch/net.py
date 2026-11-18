import time
import urllib.error
import urllib.request

from .errors import AuthError, PaidRequiredError, ProviderError, QuotaError

USER_AGENT = "Mozilla/5.0 (compatible; subfetch)"


def http_get(url, timeout=30, retries=3, headers=None):
    """GET with retries for *transient* failures only (network errors, 5xx)."""
    hdrs = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    hdrs.update(headers or {})
    delay = 1.0
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 402:
                raise PaidRequiredError(
                    "API downloads need a paid plan (HTTP 402). "
                    "Use 'Open page' + 'Import file' for this provider.")
            if e.code == 429:
                raise QuotaError("Rate limit / quota reached (HTTP 429).")
            if e.code in (401, 403):
                raise AuthError(f"HTTP {e.code}: check your API key / login.")
            if e.code >= 500 and attempt < retries:
                time.sleep(delay)
                delay *= 3
                continue
            raise ProviderError(f"HTTP {e.code}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < retries:
                time.sleep(delay)
                delay *= 3
                continue
            raise ProviderError(f"Network error: {getattr(e, 'reason', e)}")
