import shutil
from pathlib import Path

from .errors import SubfetchError
from .procutil import run_cancellable


def pick_audio(probe):
    """Ordinal (among audio streams) of the track to sync against: the default one, else the first."""
    if probe and probe.audio:
        for i, a in enumerate(probe.audio):
            if a.default:
                return i
    return 0


def extract_audio(video, ordinal, out_wav, cfg, ctl):
    """16 kHz mono wav of one audio track. Done once per video and reused for every candidate
    (and later for the verification clips)."""
    name = cfg.get("tools", "ffmpeg", "ffmpeg")
    exe = shutil.which(name) or (name if Path(name).is_file() else None)
    if not exe:
        raise SubfetchError("ffmpeg not found (put it on PATH or set [tools] ffmpeg).")
    cmd = [exe, "-nostdin", "-y", "-v", "error", "-i", str(video), "-map", f"0:a:{ordinal}",
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_wav)]
    rc, out = run_cancellable(cmd, ctl, timeout=3600)
    if rc != 0 or not Path(out_wav).is_file():
        raise SubfetchError(f"audio extraction failed: {out.strip()[-200:]}")
    return Path(out_wav)


def read_clip(wav_path, start, end):
    """float32 mono samples of [start, end] seconds from the 16 kHz wav."""
    import wave

    import numpy as np
    with wave.open(str(wav_path), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        a, b = max(0, int(start * sr)), min(n, int(end * sr))
        if b <= a:
            return np.zeros(0, dtype=np.float32)
        w.setpos(a)
        raw = w.readframes(b - a)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def speech_mask(wav_path, aggressiveness=2, ctl=None):
    """One bool per 30 ms frame: does WebRTC-VAD hear speech? (language independent)"""
    import wave

    import numpy as np
    import webrtcvad

    from .errors import StopRequested
    vad = webrtcvad.Vad(int(aggressiveness))
    fr = 480                                    # 30 ms at 16 kHz
    out = []
    with wave.open(str(wav_path), "rb") as w:
        while True:
            raw = w.readframes(fr * 2000)       # 60 s per chunk
            if not raw:
                break
            if ctl is not None and ctl.stopped:
                raise StopRequested()
            for i in range(len(raw) // (fr * 2)):
                out.append(vad.is_speech(raw[i * fr * 2:(i + 1) * fr * 2], 16000))
    return np.array(out, dtype=bool)
