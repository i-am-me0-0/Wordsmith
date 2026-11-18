"""OpenSubtitles legacy REST API (rest.opensubtitles.org): free, no account and no API key.

It searches the same big database as opensubtitles.com, by file hash (exact release match), by IMDb id
or by title. Anonymous use is rate-limited, so a 429 disables the provider for the rest of the run.
NOTE: written from the public API description and not run against the live service from the
development environment - press 'Test providers' in Settings and send me the log if it misbehaves.
"""
import gzip
import json
import urllib.parse

from ..errors import ProviderDisabled, ProviderError
from ..files import opensubtitles_hash
from ..models import Candidate
from ..net import http_get
from .base import Provider

BASE = "https://rest.opensubtitles.org/search"
AGENT = "TemporaryUserAgent"          # the API's documented anonymous user agent

# our 2-letter codes -> the API's sublanguageid (ISO 639-2/B)
SUBLANG = {
    "en": "eng", "nl": "dut", "fr": "fre", "de": "ger", "es": "spa", "it": "ita", "pt": "por", "ja": "jpn",
    "ko": "kor", "zh": "chi", "ru": "rus", "ar": "ara", "tr": "tur", "pl": "pol", "sv": "swe", "da": "dan",
    "no": "nor", "fi": "fin", "cs": "cze", "el": "ell", "he": "heb", "hu": "hun", "ro": "rum", "id": "ind",
    "th": "tha", "vi": "vie", "uk": "ukr", "hi": "hin", "bg": "bul", "hr": "hrv", "sr": "scc", "sk": "slo",
    "sl": "slv", "ca": "cat", "ms": "may",
}


def _imdb_num(tt):
    try:
        return str(int(str(tt).lower().lstrip("t")))
    except (TypeError, ValueError):
        return None


class OpenSubtitlesOrgProvider(Provider):
    name = "osorg"
    trust = 4

    def _get(self, parts):
        url = BASE + "/" + "/".join(f"{k}-{urllib.parse.quote(str(v), safe='')}" for k, v in parts)
        raw = http_get(url, timeout=30, headers={"User-Agent": AGENT, "X-User-Agent": AGENT,
                                                 "Accept": "application/json"})
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            raise ProviderError("OpenSubtitles returned something that isn't JSON")
        if isinstance(data, dict):
            raise ProviderError(str(data.get("message") or data.get("error") or "unexpected reply")[:120])
        return data

    def _queries(self, media, lang3):
        """Most specific first. Parts are in the alphabetical order the API documents."""
        out = []
        try:
            h = opensubtitles_hash(media.path)
            if h:
                out.append([("moviebytesize", media.path.stat().st_size), ("moviehash", h),
                            ("sublanguageid", lang3)])
        except OSError:
            pass
        if media.kind == "episode":
            own = _imdb_num(media.imdb_id)
            if own:                                   # the id in the file name is the episode's own
                out.append([("imdbid", own), ("sublanguageid", lang3)])
            series = _imdb_num(media.series_imdb_id)
            if series and media.season is not None:
                out.append([("episode", media.episode), ("imdbid", series), ("season", media.season),
                            ("sublanguageid", lang3)])
            if media.title and media.season is not None:
                out.append([("episode", media.episode), ("query", media.title.lower()),
                            ("season", media.season), ("sublanguageid", lang3)])
        else:
            if _imdb_num(media.imdb_id):
                out.append([("imdbid", _imdb_num(media.imdb_id)), ("sublanguageid", lang3)])
            if media.title:
                out.append([("query", media.title.lower()), ("sublanguageid", lang3)])
        return out

    def search(self, media, language):
        lang3 = SUBLANG.get(language.lower())
        if lang3 is None:
            return []
        seen, cands, errors = set(), [], []
        for parts in self._queries(media, lang3):
            try:
                items = self._get(parts)
            except ProviderDisabled:            # quota / blocked: the whole provider is out for this run
                raise
            except ProviderError as e:
                errors.append(str(e))
                continue
            for it in items:
                sid = it.get("IDSubtitleFile") or it.get("SubDownloadLink")
                if not sid or sid in seen or str(it.get("SubFormat", "srt")).lower() != "srt":
                    continue
                if str(it.get("SubLanguageID", lang3)).lower() != lang3:
                    continue
                try:
                    season, episode = int(it.get("SeriesSeason") or 0), int(it.get("SeriesEpisode") or 0)
                except ValueError:
                    season = episode = 0
                if media.kind == "episode" and season and episode and (season, episode) != (media.season, media.episode):
                    continue
                seen.add(sid)
                cands.append(Candidate(
                    provider=self.name,
                    name=str(it.get("MovieReleaseName") or it.get("SubFileName") or ""),
                    url=str(it.get("SubDownloadLink") or ""),
                    page=str(it.get("SubtitlesLink") or ""),
                    author=str(it.get("UserNickName") or "opensubtitles"),
                    hi=str(it.get("SubHearingImpaired", "0")) == "1",
                    hash_match=str(it.get("MatchedBy", "")).lower() == "moviehash",
                    lang=language, season=season or None, episode=episode or None, trust=self.trust))
        if not cands and errors:
            raise ProviderError(errors[-1])
        return [c for c in cands if c.url]

    def download(self, cand, media):
        data = http_get(cand.url, timeout=60, headers={"User-Agent": AGENT})
        if data[:2] == b"\x1f\x8b":
            try:
                data = gzip.decompress(data)
            except OSError as e:
                raise ProviderError(f"could not unpack the download ({e})")
        return data

    def test(self):
        try:
            items = self._get([("imdbid", "133093"), ("sublanguageid", "eng")])
            return (True, f"reachable, {len(items)} result(s) for a test search") if items else \
                (False, "reachable but returned nothing for a test search")
        except ProviderError as e:
            return False, str(e)
