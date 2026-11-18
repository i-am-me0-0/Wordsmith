"""ffsubsync wrapper (subprocess, so Stop can kill it and it can live in another venv).

ffsubsync aligns the subtitle's timing to detected speech in the audio and corrects offset
and framerate drift. Its log reports offset / framerate scale / a raw alignment score; we parse
those tolerantly. The raw score is not normalised, so we divide it by the number of 10 ms
frames compared (see `ratio`). That normalisation is PROVISIONAL until calibrated on real
files: run  python -m subfetch.syncdiag <video> <subtitle>  and look at the numbers.
"""
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from .errors import SubfetchError
from .procutil import run_cancellable

BOOT = "import sys; from ffsubsync.ffsubsync import main; sys.exit(main())"
SYNC_EXTS = {".srt", ".ass", ".ssa"}
_cached = {"checked": False, "cmd": None, "why": ""}


@dataclass
class SyncResult:
    ok: bool
    out_path: Path | None = None
    offset: float | None = None
    scale: float | None = None
    score: float | None = None
    ratio: float | None = None
    error: str = ""
    output: str = ""


def _candidates(cfg):
    custom = (cfg.get("sync", "command", "") or "").strip()
    if custom:
        yield [custom] if Path(custom).is_file() else custom.split()
        return
    scripts = str(Path(sys.executable).parent)
    for exe in ("ffs", "ffsubsync"):
        found = shutil.which(exe, path=os.pathsep.join([scripts, str(Path(scripts) / "Scripts")])) or shutil.which(exe)
        if found:
            yield [found]
    yield [sys.executable, "-m", "ffsubsync"]
    yield [sys.executable, "-c", BOOT]


def get_sync_command(cfg, force=False):
    """First working ffsubsync invocation (cached), or None. Returns (cmd, explanation)."""
    if _cached["checked"] and not force:
        return _cached["cmd"], _cached["why"]
    _cached.update(checked=True, cmd=None, why="ffsubsync not found (pip install ffsubsync)")
    for cmd in _candidates(cfg):
        try:
            rc, out = run_cancellable(cmd + ["--help"], timeout=60)
        except SubfetchError:
            continue
        if rc == 0 and "usage" in out.lower():
            _cached.update(cmd=cmd, why="ffsubsync via " + " ".join(cmd)[:80])
            break
    return _cached["cmd"], _cached["why"]


def _num(text, pattern):
    m = re.search(pattern, text, re.I)
    if not m:
        return None
    try:
        v = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    suffix = (m.group(2) or "").lower() if m.lastindex and m.lastindex >= 2 else ""
    return v * {"k": 1e3, "m": 1e6}.get(suffix, 1)


def sync_subtitle(cmd, reference, sub_in, sub_out, cfg, ctl, span_seconds=None,
                  max_offset=None, fix_framerate=None):
    """max_offset / fix_framerate override the config (used to refine an already re-anchored file:
    small window, no second framerate guess)."""
    window = int(max_offset if max_offset is not None else cfg.get("sync", "max_offset_seconds", 60))
    full = cmd + [str(reference), "-i", str(sub_in), "-o", str(sub_out),
                  "--max-offset-seconds", str(max(1, window))]
    if fix_framerate is False or (fix_framerate is None and not cfg.get("sync", "fix_framerate", True)):
        full.append("--no-fix-framerate")
    rc, out = run_cancellable(full, ctl, timeout=int(cfg.get("sync", "timeout_seconds", 900)))
    if rc != 0 or not Path(sub_out).is_file():
        return SyncResult(False, error=f"ffsubsync exit {rc}: {out.strip()[-300:]}", output=out)
    offset = _num(out, r"offset seconds:\s*(-?[\d.]+)")
    scale = _num(out, r"framerate (?:scale factor|ratio):\s*([\d.]+)")
    score = _num(out, r"score:\s*(-?[\d.,]+)\s*([kKmM])?")
    ratio = None
    if score is not None and span_seconds:
        ratio = score / max(1.0, span_seconds * 100)      # 100 frames per second
    return SyncResult(True, Path(sub_out), offset, scale, score, ratio, output=out)


def evaluate(res, cfg):
    """None if the sync result is acceptable, else a reason to reject the candidate."""
    max_off = float(cfg.get("sync", "reject_offset_over", 45))
    floor = float(cfg.get("sync", "reject_ratio", 0.0))
    if res.offset is not None and abs(res.offset) > max_off:
        return f"needed a {res.offset:+.0f}s shift (> {max_off:.0f}s, probably a different cut)"
    if res.ratio is not None and res.ratio < floor:
        return f"sync match is negative ({res.ratio:.2f}): the audio does not match"
    return None


def describe_sync(cfg):
    cmd, why = get_sync_command(cfg, force=True)
    return ("Sync: " + why) if cmd else ("Sync: NOT available - " + why +
                                         ". Subtitles will be saved unsynced.")
