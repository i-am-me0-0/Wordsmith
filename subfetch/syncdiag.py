"""Calibration helper:  python -m subfetch.syncdiag <video> <subtitle.srt> [more subtitles...]
Prints what ffsubsync reports and how our checks judge it. Run it on a few GOOD and a few
WRONG subtitles and send me the numbers so the thresholds can be set from real data."""
import sys
import tempfile
import time
from pathlib import Path

from .audio import extract_audio, pick_audio
from .config import Config
from .control import RunControl
from .probe import run_ffprobe
from .parsing import parse_media
from .pipeline import VideoJob
from .subparse import check_sanity, parse_cues
from .verify import timing_report, verify_candidate
from .sync import evaluate, get_sync_command, sync_subtitle


def main(argv=None):
    argv = argv or sys.argv[1:]
    if len(argv) < 2:
        print(__doc__)
        return 1
    cfg, ctl = Config.load(), RunControl()
    video, subs = Path(argv[0]), [Path(a) for a in argv[1:]]
    probe = run_ffprobe(video, cfg.get("tools", "ffprobe", "ffprobe"))
    print(f"duration {probe.duration}s, audio {[(a.lang, a.default) for a in probe.audio]}")
    cmd, why = get_sync_command(cfg)
    print(why)
    if not cmd:
        return 2
    job = VideoJob(parse_media(video), probe, cfg, ctl, print)
    lang = cfg.languages()[0]
    with tempfile.TemporaryDirectory() as tmp:
        wav = job.wav = extract_audio(video, pick_audio(probe), Path(tmp) / "a.wav", cfg, ctl)
        for s in subs:
            cues = parse_cues(s.read_bytes(), s.suffix)
            span = min(max(c.end for c in cues), probe.duration or 1e9) if cues else None
            print(f"\n== {s.name}: {len(cues)} cues, sanity: {check_sanity(cues, probe.duration, cfg)}")
            res = sync_subtitle(cmd, wav, s, Path(tmp) / ("o" + s.suffix), cfg, ctl, span)
            print(f"ok={res.ok} offset={res.offset} scale={res.scale} score={res.score} ratio={res.ratio}")
            print(f"verdict: {evaluate(res, cfg) or 'accepted'}")
            if res.ok:
                data = res.out_path.read_bytes()
                for tier in ("timing", "text"):
                    try:
                        t0 = time.time()
                        vr = verify_candidate(job, data, s.suffix, lang, True, cfg, ctl, print,
                                              force_tier=tier)
                        print(f"verify[{tier}]: {vr.status} - {vr.detail}  ({time.time() - t0:.1f}s)")
                    except Exception as e:  # noqa: BLE001
                        print(f"verify[{tier}]: error - {e}")
                print("timing calibration (vad aggressiveness, position, p0, shifted, gain, phi0, z):")
                for r in timing_report(job, parse_cues(data, s.suffix),
                                       probe.duration or max(c.end for c in parse_cues(data, s.suffix)),
                                       cfg, ctl):
                    print(f"  vad{r['agg']} {r['pos']:>2}%  n={r['cues']:<3} p0={r['p0']:.2f} "
                          f"shifted={r['null']:.2f} gain={r['gain']:+.2f}  "
                          f"phi0={r['phi0']:+.2f} z={r['z']:+.1f}")
    job.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
