"""File name / folder parsing for your naming scheme.

  Movie:  A Minecraft Movie (2025) [WebRip 720p x264 ESub] [tt3566834].mkv
  Series: Knight Rider (2008-2009) [tt1213404]\\Season 01\\
          Knight Rider - S01E01 [A Knight in Shining Armor (720p WEB-HD x264)] [tt1236283].mkv

For episodes the id in the *file* name is the episode's IMDb id, the id in the
*series folder* name is the show's. Providers want the show's id + season/episode.
"""
import re
from pathlib import Path

from .models import MediaInfo

BRACKET_RE = re.compile(r"\[[^\]]*\]")
IMDB_RE = re.compile(r"(?<![A-Za-z0-9])tt\d{6,9}(?![A-Za-z0-9])")
YEAR_RE = re.compile(r"\(\s*((?:19|20)\d{2})(?:\s*[-\u2013]\s*(?:(?:19|20)\d{2})?)?\s*\)")
SE_RE = re.compile(
    r"(?<![A-Za-z0-9])[Ss](\d{1,2})[ ._-]?[Ee](\d{1,3})(?:[ ._-]?-?[Ee](\d{1,3}))?(?![0-9])")
X_RE = re.compile(r"(?<![A-Za-z0-9])(\d{1,2})x(\d{2,3})(?![A-Za-z0-9])")
SEASON_DIR_RE = re.compile(r"^(?:season|series|staffel|s)[ ._-]*(\d{1,2})$", re.I)


def episode_of(name):
    """(season, episode) found in any file name, or None."""
    bare = BRACKET_RE.sub(" ", Path(name).stem)
    m = SE_RE.search(bare) or X_RE.search(bare)
    return (int(m.group(1)), int(m.group(2))) if m else None


def clean_title(text):
    t = BRACKET_RE.sub(" ", text)
    t = YEAR_RE.sub(" ", t)
    if " " not in t.strip() and ("." in t or "_" in t):      # scene style Show.Name.
        t = t.replace(".", " ").replace("_", " ")
    return re.sub(r"\s+", " ", t).strip(" -._")


def parse_media(path):
    path = Path(path)
    stem = path.stem
    ids = IMDB_RE.findall(stem)
    own = ids[0] if ids else None
    bare = BRACKET_RE.sub(" ", stem)
    brackets = [b[1:-1].strip() for b in BRACKET_RE.findall(stem)]
    release = " ".join(b for b in brackets if not IMDB_RE.fullmatch(b))

    season_dir, folder_name, folder_id = None, "", None
    for parent in list(path.parents)[:3]:
        name = parent.name
        sm = SEASON_DIR_RE.match(name)
        if sm:
            season_dir = int(sm.group(1))
            continue
        fid = IMDB_RE.search(name)
        if fid and not folder_id:
            folder_id, folder_name = fid.group(0), name
            break

    m = SE_RE.search(bare) or X_RE.search(bare)
    if m:
        season = int(m.group(1))
        episode = int(m.group(2))
        end = int(m.group(3)) if m.lastindex and m.lastindex >= 3 and m.group(3) else None
        title = clean_title(bare[:m.start()]) or clean_title(folder_name)
        ym = YEAR_RE.search(folder_name) or YEAR_RE.search(bare)
        return MediaInfo(
            path=path, kind="episode", title=title,
            year=ym.group(1) if ym else None,
            imdb_id=own, series_imdb_id=folder_id,
            season=season if season is not None else season_dir,
            episode=episode, episode_end=end, release=release)

    ym = YEAR_RE.search(bare)
    return MediaInfo(
        path=path, kind="movie", title=clean_title(bare),
        year=ym.group(1) if ym else None,
        imdb_id=own or folder_id, release=release)
