"""ffprobe wrapper: internal subtitle tracks, audio tracks, duration. Results are cached
on disk (keyed by size + mtime) so rescanning 200 episodes is instant the second time."""
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .errors import SubfetchError
from .langs import normalize


@dataclass
class SubTrack:
    index: int
    codec: str
    lang: str | None = None
    title: str = ""
    forced: bool = False
    default: bool = False
    hi: bool = False


@dataclass
class AudioTrack:
    index: int
    codec: str
    lang: str | None = None
    title: str = ""
    default: bool = False


@dataclass
class ProbeInfo:
    duration: float | None = None
    subs: list = field(default_factory=list)
    audio: list = field(default_factory=list)


def parse_ffprobe(data):
    if not isinstance(data, dict):
        raise ValueError("ffprobe JSON must contain an object")
    info = ProbeInfo()
    try:
        info.duration = float((data.get("format") or {}).get("duration"))
    except (TypeError, ValueError):
        pass
    for s in data.get("streams") or []:
        if not isinstance(s, dict):
            continue
        kind = s.get("codec_type")
        if kind not in ("subtitle", "audio"):
            continue
        raw_tags = s.get("tags")
        tags = {str(k).lower(): v for k, v in raw_tags.items()} if isinstance(raw_tags, dict) else {}
        disp = s.get("disposition")
        if not isinstance(disp, dict):
            disp = {}
        title = tags.get("title")
        title = title if isinstance(title, str) else ""
        lang = normalize(tags.get("language"))
        if kind == "subtitle":
            info.subs.append(SubTrack(
                index=s.get("index", -1), codec=s.get("codec_name", "?"), lang=lang, title=title,
                forced=bool(disp.get("forced")) or "forced" in title.lower(),
                default=bool(disp.get("default")),
                hi=bool(disp.get("hearing_impaired")) or "sdh" in title.lower()))
        else:
            info.audio.append(AudioTrack(
                index=s.get("index", -1), codec=s.get("codec_name", "?"), lang=lang,
                title=title, default=bool(disp.get("default"))))
    return info


def run_ffprobe(path, ffprobe="ffprobe"):
    exe = shutil.which(ffprobe) or (ffprobe if Path(ffprobe).is_file() else None)
    if not exe:
        raise SubfetchError("ffprobe not found (it ships with ffmpeg). "
                            "Put it on PATH or set [tools] ffprobe in the config.")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            [exe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True, timeout=60, creationflags=flags)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SubfetchError(f"ffprobe failed: {e}")
    if proc.returncode != 0:
        raise SubfetchError(f"ffprobe error on {Path(path).name}: "
                            f"{proc.stderr.decode('utf-8', 'replace').strip()[:200]}")
    try:
        return parse_ffprobe(json.loads(proc.stdout.decode("utf-8", "replace")))
    except (TypeError, ValueError):
        raise SubfetchError("ffprobe returned invalid JSON")


class ProbeCache:
    def __init__(self, path):
        self.path = Path(path)
        self.data = {}
        self.dirty = False
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {}

    def get(self, video_path, ffprobe="ffprobe"):
        p = Path(video_path)
        st = p.stat()
        key = str(p)
        hit = self.data.get(key)
        if hit and hit.get("size") == st.st_size and hit.get("mtime") == st.st_mtime_ns:
            d = hit["info"]
            return ProbeInfo(d.get("duration"),
                             [SubTrack(**t) for t in d.get("subs", [])],
                             [AudioTrack(**t) for t in d.get("audio", [])])
        info = run_ffprobe(p, ffprobe)
        self.data[key] = {"size": st.st_size, "mtime": st.st_mtime_ns, "info": asdict(info)}
        self.dirty = True
        return info

    def save(self):
        if not self.dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        except OSError:
            pass
