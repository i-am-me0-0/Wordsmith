from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MediaInfo:
    path: Path
    kind: str = "movie"                 # "movie" | "episode"
    title: str = ""                     # movie title, or series title for episodes
    year: str | None = None
    imdb_id: str | None = None          # id found in the file name (movie id / episode id)
    series_imdb_id: str | None = None   # id found in the series folder name
    season: int | None = None
    episode: int | None = None
    episode_end: int | None = None
    release: str = ""                   # text inside [...] other than the imdb id

    @property
    def label(self):
        if self.kind == "episode" and self.season is not None and self.episode is not None:
            return f"{self.title} S{self.season:02d}E{self.episode:02d}"
        return self.path.stem


@dataclass
class Candidate:
    provider: str
    name: str
    url: str = ""                       # provider-specific download handle
    page: str = ""                      # human page (for 'open in browser')
    author: str = ""
    hi: bool = False
    lang: str = ""
    hash_match: bool = False
    season: int | None = None
    episode: int | None = None
    trust: int = 0
    fit: int = 0
    score: int = 0
    extra: object = None                # provider-private object (e.g. subliminal Subtitle)


@dataclass
class Result:
    status: str
    path: Path | None = None
    detail: str = ""
    candidates: list = field(default_factory=list)
    done_langs: list = field(default_factory=list)
    note: str = ""
    checks: list = field(default_factory=list)       # CheckResult for existing subtitles
    handled: list = field(default_factory=list)      # paths fixed/moved by the resolve step
    fetch_status: str = ""                           # outcome of downloading only
    refetch: list = field(default_factory=list)      # languages that lost their (bad) subtitle
    raw: object = None                               # the downloaded bytes of a manual import (kept for a re-run)


@dataclass
class CheckResult:
    path: Path
    lang: str | None
    status: str            # "ok" | "out_of_sync" | "bad" | "unchecked"
    detail: str = ""
    offset: float | None = None
    ratio: float | None = None       # ffsubsync match score (higher = better aligned)
    n_cues: int = 0