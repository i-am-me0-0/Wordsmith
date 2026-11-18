"""How well is a subtitle aligned with the audio?  Compare tools / files:

    python -m subfetch.alignreport "video.mkv" ours.srt autosubsync.srt

For every subtitle it finds, in 8 windows across the video, the extra shift (-1.5 .. +1.5 s) that
would line it up best with detected speech, and prints the median. 0.00 = perfectly aligned;
negative = the subtitle should move earlier. Resolution is 0.03 s (the speech detector's frame)."""
import statistics
import sys
import tempfile
from pathlib import Path

from .audio import extract_audio, pick_audio, speech_mask
from .config import Config
from .control import RunControl
from .probe import run_ffprobe
from .subparse import parse_cues
from .verify import _phi


def residual_shifts(mask, cues, total, positions=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9)):
    import numpy as np
    shifts = [round(x, 2) for x in np.arange(-1.5, 1.5001, 0.03)]
    rows = []
    for frac in positions:
        center, half = frac * total, 180.0
        near = [c for c in cues if abs(c.start - center) <= half + 100]
        if len([c for c in near if abs(c.start - center) <= half]) < 8:
            continue
        scores = [(_phi(mask, near, center, half, s), s) for s in shifts]
        scores = [(p, s) for p, s in scores if p is not None]
        if not scores:
            continue
        best_p, best_s = max(scores)
        zero = next((p for p, s in scores if abs(s) < 0.015), None)
        rows.append((frac, best_s, best_p, zero))
    return rows


def main(argv=None):
    argv = argv or sys.argv[1:]
    if len(argv) < 2:
        print(__doc__)
        return 1
    cfg, ctl = Config.load(), RunControl()
    video, subs = Path(argv[0]), [Path(a) for a in argv[1:]]
    probe = run_ffprobe(video, cfg.get("tools", "ffprobe", "ffprobe"))
    total = probe.duration or 0
    with tempfile.TemporaryDirectory() as tmp:
        wav = extract_audio(video, pick_audio(probe), Path(tmp) / "a.wav", cfg, ctl)
        mask = speech_mask(wav, cfg.get("verify", "vad_aggressiveness", 2), ctl)
    for s in subs:
        cues = parse_cues(s.read_bytes(), s.suffix)
        rows = residual_shifts(mask, cues, total or max(c.end for c in cues))
        print(f"\n== {s.name}  ({len(cues)} cues)")
        for frac, shift, best, zero in rows:
            print(f"   {int(frac * 100):>3}%  best extra shift {shift:+.2f}s   (phi {best:+.2f}, at 0: {zero if zero is None else format(zero, '+.2f')})")
        if rows:
            print(f"   -> median extra shift needed: {statistics.median(r[1] for r in rows):+.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
