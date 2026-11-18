"""Multi-part ("local") re-timing.

ffsubsync finds ONE offset (and one framerate scale) for the whole subtitle. A subtitle that is right at
the start but 0.5 s late in the middle and 0.8 s late at the end (different cut, slow drift, a joined
file) cannot be fixed that way, and the single measured offset hides it.

Here the video is split into windows (about 4 minutes each). For every window the speech detector finds
the small extra shift (+-2 s) that lines the subtitle up best with the speech, and the subtitle is
re-timed with those shifts, smoothly interpolated between window centres. It is conservative:
  - windows whose peak is not clearly above the noise (z-score vs far-away shifts) are ignored,
  - nothing happens unless at least two windows are off by `local_trigger` seconds or more,
  - the result is only used if the subtitle then matches the speech better in the windows.
"""
import statistics
from dataclasses import dataclass

from .subparse import Cue, retime_map
from .verify import FINE_SHIFTS, _phi


@dataclass
class LocalFix:
    content: bytes
    detail: str
    max_shift: float
    windows: int


def window_residuals(mask, cues, total, cfg):
    """-> [(centre, best extra shift, phi at best, z)] for the windows that have enough dialogue."""
    import numpy as np
    n = int(cfg.get("sync", "local_windows", 12))
    half = float(cfg.get("sync", "local_half_window", 120))
    search = float(cfg.get("sync", "local_search", 2.0))
    step = 0.03
    shifts = [float(x) for x in np.arange(-search, search + 1e-9, step)]
    rows = []
    for k in range(n):
        centre = (k + 0.5) / n * total
        near = [c for c in cues if abs(c.start - centre) <= half + 100]
        inside = [c for c in near if abs(c.start - centre) <= half and c.end - c.start >= 0.5 and c.text]
        if len(inside) < 6:
            continue
        scored = []
        for s in shifts:
            p = _phi(mask, near, centre, half, s)
            if p is not None:
                scored.append((p, s))
        nulls = [p for p in (_phi(mask, near, centre, half, s) for s in FINE_SHIFTS) if p is not None]
        if len(scored) < 20 or len(nulls) < 8:
            continue
        best_p, best_s = max(scored)
        sd = statistics.pstdev(nulls) or 1e-6
        rows.append((centre, best_s, best_p, (best_p - statistics.mean(nulls)) / sd))
    return rows


def local_resync(mask, content, ext, cues, total, cfg, log=lambda m: None):
    """-> LocalFix or None (None = the subtitle is consistent, or the evidence is too weak to touch it)."""
    import numpy as np
    z_min = float(cfg.get("sync", "local_min_z", 3.0))
    trigger = float(cfg.get("sync", "local_trigger", 0.30))
    rows = [r for r in window_residuals(mask, cues, total, cfg) if r[3] >= z_min]
    if len(rows) < 4:
        return None
    centres = [r[0] for r in rows]
    raw = [r[1] for r in rows]
    smooth = [statistics.median(raw[max(0, i - 1):i + 2]) for i in range(len(raw))]   # one odd window can't steer
    if sum(1 for x in smooth if abs(x) >= trigger) < 2:
        return None

    def fn(t):
        return t + float(np.interp(t, centres, smooth))

    half = float(cfg.get("sync", "local_half_window", 120))
    moved = [Cue(fn(c.start), fn(c.end), c.text) for c in cues]
    gains = []
    for centre in centres:
        before = _phi(mask, [c for c in cues if abs(c.start - centre) <= half + 100], centre, half, 0.0)
        after = _phi(mask, [c for c in moved if abs(c.start - centre) <= half + 100], centre, half, 0.0)
        if before is not None and after is not None:
            gains.append(after - before)
    if len(gains) < 4:
        return None
    if statistics.mean(gains) < float(cfg.get("sync", "local_min_gain", 0.01)) or \
            sum(1 for g in gains if g < -0.03) > max(1, len(gains) // 4):
        log(f"  local check: parts differ by {min(smooth):+.2f}..{max(smooth):+.2f}s but re-timing them "
            f"does not match the speech better (mean gain {statistics.mean(gains):+.3f}) - left as it is")
        return None
    detail = (f"timing differed between parts ({min(smooth):+.2f}..{max(smooth):+.2f}s over "
              f"{len(rows)} parts) - re-timed part by part")
    return LocalFix(retime_map(content, ext, fn), detail, max(abs(x) for x in smooth), len(rows))
