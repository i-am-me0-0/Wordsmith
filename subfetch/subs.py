"""External subtitle files next to a video, with their language tags.

  Movie.en.srt  Movie.nl.forced.srt  Movie.eng.sdh.srt  Movie.srt (untagged)  Movie.idx/.sub  Movie.sup
Files whose tag part has unknown words ('Movie.Extended.en.srt' next to 'Movie.mkv') are
treated as belonging to a different video and ignored.
"""
import os
from dataclasses import dataclass
from pathlib import Path

from .langs import normalize

TEXT_EXTS = {".srt", ".ass", ".ssa", ".sub", ".vtt"}
PRESENCE_EXTS = TEXT_EXTS | {".idx", ".sup"}      # bitmap/other formats still count as 'present'
FLAGS = {"forced", "sdh", "hi", "cc", "default", "full", "signs", "hearing", "impaired", "whisper"}


@dataclass
class ExternalSub:
    path: Path
    lang: str | None = None      # None = untagged / unknown
    forced: bool = False
    sdh: bool = False
    generated: bool = False      # written by subfetch's Whisper transcription (Movie.en.whisper.srt)


def parse_tags(tagpart):
    """'en.forced' -> ('en', True, False, False).  Returns None if the tag part has unknown words.
    'en.whisper' -> ('en', False, False, True): a subtitle generated from the audio."""
    lang, forced, sdh, generated = None, False, False, False
    for tok in [t for t in tagpart.lower().split(".") if t]:
        if tok == "hi" and lang is not None:          # 'en.hi' = hearing impaired; bare 'hi' = Hindi
            sdh = True
        elif tok in FLAGS and tok != "hi":
            generated = generated or tok == "whisper"
            forced = forced or tok == "forced"
            sdh = sdh or tok in ("sdh", "cc", "hearing", "impaired")
        else:
            code = normalize(tok)
            if code is None or lang is not None:
                return None
            lang = code
    return lang, forced, sdh, generated


def list_external(video_path):
    video_path = Path(video_path)
    stem_l = video_path.stem.lower()
    out = []
    try:
        names = os.listdir(video_path.parent)
    except OSError:
        return out
    for f in names:
        p = Path(f)
        if p.suffix.lower() not in PRESENCE_EXTS:
            continue
        base = p.stem
        if base.lower() == stem_l:
            tagpart = ""
        elif base.lower().startswith(stem_l + "."):
            tagpart = base[len(stem_l) + 1:]
        else:
            continue
        parsed = parse_tags(tagpart)
        if parsed is None:
            continue
        out.append(ExternalSub(video_path.parent / f, *parsed))
    return sorted(out, key=lambda e: e.path.name.lower())
