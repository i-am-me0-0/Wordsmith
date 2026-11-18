import json
import urllib.parse

from ..errors import ProviderDisabled, ProviderError, QuotaError
from ..models import Candidate
from ..net import http_get
from .base import Provider

API_URL = "https://api.subdl.com/api/v1/subtitles"
DL_BASE = "https://dl.subdl.com"


class SubdlProvider(Provider):
    name = "subdl"
    trust = 5

    def __init__(self, cfg):
        super().__init__(cfg)
        self.api_key = (cfg.get("subdl", "api_key") or "").strip()

    def _query(self, params):
        raw = http_get(API_URL + "?" + urllib.parse.urlencode(params))
        try:
            data = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            raise ProviderError("SubDL returned something that isn't JSON.")
        if data.get("status") is False:
            msg = str(data.get("error") or "SubDL reported an error.")
            if "limit" in msg.lower():
                raise QuotaError(msg)
            raise ProviderError(msg)
        return data.get("subtitles") or []

    def search(self, media, language):
        if not self.api_key:
            raise ProviderDisabled("no SubDL API key in config")
        base = {"api_key": self.api_key, "languages": language.upper(), "subs_per_page": 30}
        attempts = []
        if media.kind == "episode":
            base.update(type="tv", season_number=media.season, episode_number=media.episode)
            if media.series_imdb_id:
                attempts.append({**base, "imdb_id": media.series_imdb_id})
            if media.title:
                p = {**base, "film_name": media.title}
                if media.year:
                    p["year"] = media.year
                attempts.append(p)
        else:
            base["type"] = "movie"
            if media.imdb_id:
                attempts.append({**base, "imdb_id": media.imdb_id})
            if media.title:
                p = {**base, "film_name": media.title}
                if media.year:
                    p["year"] = media.year
                attempts.append(p)
        for params in attempts:
            items = self._query(params)
            cands = [c for c in (self._normalise(i, media) for i in items) if c]
            if cands:
                return cands
        return []

    def _normalise(self, item, media):
        if not item.get("url") or item.get("full_season"):   # season packs: skipped for now
            return None
        season, episode = item.get("season"), item.get("episode")
        if media.kind == "episode" and season is not None and episode is not None:
            if (season, episode) != (media.season, media.episode):
                return None
        page = item.get("subtitlePage") or ""
        return Candidate(
            provider=self.name,
            name=item.get("release_name") or item.get("name") or "",
            url=item["url"],
            page=urllib.parse.urljoin("https://subdl.com", page) if page else "",
            author=item.get("author") or "",
            hi=bool(item.get("hi")),
            lang=item.get("language") or item.get("lang") or "",
            season=season, episode=episode, trust=self.trust)

    def download(self, cand, media):
        url = cand.url
        if not url.startswith("http"):
            url = DL_BASE + (url if url.startswith("/") else "/" + url)
        try:
            return http_get(url, timeout=60)
        except ProviderError:
            if not self.api_key:
                raise
            return http_get(url + "?api_key=" + urllib.parse.quote(self.api_key), timeout=60)

    def test(self):
        if not self.api_key:
            return False, "no API key set"
        try:
            self._query({"api_key": self.api_key, "film_name": "Inception", "type": "movie",
                         "languages": "EN", "subs_per_page": 1})
            return True, "API key accepted"
        except ProviderError as e:
            return False, str(e)
