import re
import unicodedata

from .models import Candidate, MediaInfo


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", strip_accents(text).lower()))


RES = ("480p", "720p", "1080p", "2160p")
GROUPS = (
    {"hevc", "x265", "h265"}, {"x264", "h264", "avc"}, {"bluray", "bdrip", "brrip"},
    {"webrip", "webdl", "web", "webhd"}, {"dvdrip", "dvd"}, {"hdtv"},
)


def score_candidate(media: MediaInfo, cand: Candidate, prefer_hi: bool):
    """Higher is better.
    fit  (0-~90): release-name similarity.  Bonuses: hash match +50, SDH +30 (if preferred),
    provider trust (0-10).  A wrong season/episode is pushed to the bottom.
    """
    vt = tokens(media.path.stem + " " + media.release)
    ct = tokens(cand.name)
    score = (len(vt & ct) / len(ct)) * 60 if ct else 0
    for res in RES:
        if res in vt and res in ct:
            score += 10
    for group in GROUPS:
        if vt & group and ct & group:
            score += 5
    cand.fit = round(score)
    total = cand.fit + cand.trust
    if cand.hash_match:
        total += 50
    if prefer_hi and cand.hi:
        total += 30
    if media.kind == "episode" and cand.season is not None and cand.episode is not None:
        if (cand.season, cand.episode) != (media.season, media.episode):
            total -= 1000
    cand.score = total
    return total
