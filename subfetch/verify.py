"""Verification: is this subtitle really for this video?  Two tiers, chosen per candidate.

TEXT tier   (subtitle language == audio language, and in [verify] text_match_languages):
    pick a dialogue line near 25% and one near 85% of the runtime, cut that audio out, transcribe
    it with faster-whisper (language forced, VAD on) and fuzzy-compare with the subtitle text.
    Up to `attempts` lines per checkpoint (next-nearest line if one is silence/music).
TIMING tier (everything else: foreign audio, other-language subs):
    no speech recognition. At the same two checkpoints, measure how much of the time the
    subtitle is on screen coincides with detected speech, versus the same subtitle shifted
    by several seconds. A subtitle that belongs to this audio shows a sharp peak at shift 0.
"""
import os
import re
import statistics
import sys
import unicodedata
from dataclasses import dataclass

from .audio import read_clip, speech_mask
from .errors import StopRequested, SubfetchError
from .subparse import parse_cues

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

FRAME = 0.03
SHIFTS = (-55, -34, -21, -13, -8, 8, 13, 21, 34, 55)
SFX_RE = re.compile(r"^\s*[\[\(♪♫#*]|[♪♫]")
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


@dataclass
class VerifyResult:
    status: str            # "pass" | "fail" | "skipped"
    tier: str = ""         # "text" | "timing"
    detail: str = ""
    reason: str = ""


# ----------------------------------------------------------------------------- whisper
_dll_state = {"done": False}


def ensure_cuda_dlls(log=lambda m: None):
    """Windows: make the cuBLAS / cuDNN DLLs installed by `pip install nvidia-cublas-cu12
    nvidia-cudnn-cu12` visible to ctranslate2 (they live in site-packages/nvidia/*/bin)."""
    if _dll_state["done"] or sys.platform != "win32":
        return
    _dll_state["done"] = True
    import site
    from pathlib import Path
    roots = {Path(p) for p in site.getsitepackages() + [site.getusersitepackages()] + sys.path if p}
    for root in roots:
        for b in (root / "nvidia").glob("*/bin") if (root / "nvidia").is_dir() else []:
            try:
                os.add_dll_directory(str(b))
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")
            log(f"  CUDA runtime DLLs: {b}")


class Transcriber:
    def __init__(self, cfg, log, model=None):
        self.cfg, self.log = cfg, log
        self.model_name = model or cfg.get("verify", "whisper_model", "small")
        self.device = str(cfg.get("verify", "device", "auto")).lower()
        self.compute = cfg.get("verify", "compute_type", "int8_float16")
        self.vad = bool(cfg.get("verify", "whisper_vad", True))
        self.model = None

    def _pick_device(self):
        if self.device != "auto":
            return self.device
        try:
            import ctranslate2
            return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            return "cpu"

    def _ensure(self):
        if self.model is None:
            ensure_cuda_dlls(self.log)
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise SubfetchError("faster-whisper not installed (pip install faster-whisper)")
            self.device = self._pick_device()
            if self.device == "cpu" and "float16" in str(self.compute):
                self.compute = "int8"
            self.log(f"  loading whisper '{self.model_name}' on {self.device} ({self.compute})…")
            self.model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute)
        return self.model

    def _run(self, audio, language, with_ts, words=False):
        """-> ([(start, end, text)], info)  (or [(start, end, word)] with words=True).
        Falls back GPU -> CPU once if CUDA fails at run time."""
        last = None
        for attempt in range(3):
            try:
                model = self._ensure()
                segs, info = model.transcribe(
                    audio, language=language, beam_size=1, vad_filter=self.vad,
                    condition_on_previous_text=False, temperature=0.0,
                    without_timestamps=not (with_ts or words), word_timestamps=words)
                if words:
                    return [(w.start, w.end, w.word.strip()) for s in segs for w in (s.words or [])], info
                return [(s.start, s.end, s.text.strip()) for s in segs], info
            except SubfetchError:
                raise
            except Exception as e:  # noqa: BLE001  (runtime errors surface while iterating segments)
                last = e
                msg = str(e).lower()
                if self.vad and "onnx" in msg:
                    self.log("  whisper VAD unavailable (onnxruntime) - continuing without it")
                    self.vad = False
                    continue
                if self.device == "cuda":
                    self.log(f"  CUDA failed ({e}) - switching whisper to CPU")
                    self.model, self.device, self.compute = None, "cpu", "int8"
                    continue
                break
        raise SubfetchError(f"whisper failed: {last}")

    def transcribe(self, audio, language):
        """-> (text, info)"""
        items, info = self._run(audio, language, False)
        return " ".join(t for _, _, t in items).strip(), info

    def segments(self, audio, language):
        """-> ([(start, end, text)] relative to the clip, info)"""
        return self._run(audio, language, True)

    def words(self, audio, language):
        """-> ([(start, end, word)] relative to the clip, info)"""
        return self._run(audio, language, True, words=True)

    def generate(self, audio, language, task="transcribe", progress=None, ctl=None, vad=None):
        """Transcribe a whole recording (path or samples) with word timestamps. Streams, so Stop and the
        progress callback work while it runs.  -> ([(start, end, text, [(s, e, word)])], info)"""
        beam = int(self.cfg.get("transcribe", "beam_size", 5))
        last = None
        use_vad = self.vad if vad is None else bool(vad)
        for attempt in range(4):
            try:
                model = self._ensure()
                kw = dict(language=language, task=task, beam_size=beam, vad_filter=use_vad,
                          condition_on_previous_text=False, temperature=[0.0, 0.2, 0.4],
                          word_timestamps=True, no_speech_threshold=0.6)
                if use_vad:     # keep the detector generous: a clipped first word is worse than a stray noise
                    kw["vad_parameters"] = {"min_silence_duration_ms": 400, "threshold": 0.35,
                                            "speech_pad_ms": 500}
                try:
                    segs, info = model.transcribe(audio, hallucination_silence_threshold=2.0, **kw)
                except TypeError:                       # older faster-whisper
                    segs, info = model.transcribe(audio, **kw)
                total = float(getattr(info, "duration", 0) or 0)
                out = []
                for s in segs:
                    if ctl is not None:
                        ctl.checkpoint()
                    out.append((s.start, s.end, s.text.strip(),
                                [(w.start, w.end, w.word.strip()) for w in (s.words or [])],
                                getattr(s, "no_speech_prob", 0.0), getattr(s, "avg_logprob", 0.0)))
                    if progress and total:
                        progress(min(1.0, s.end / total))
                return out, info
            except StopRequested:
                raise
            except SubfetchError:
                raise
            except Exception as e:  # noqa: BLE001
                last = e
                msg = str(e).lower()
                if use_vad and "onnx" in msg:
                    self.log("  whisper VAD unavailable (onnxruntime) - continuing without it")
                    self.vad = use_vad = False
                    continue
                if self.device == "cuda":
                    self.log(f"  CUDA failed ({e}) - switching whisper to CPU (this will be slow)")
                    self.model, self.device, self.compute = None, "cpu", "int8"
                    continue
                break
        raise SubfetchError(f"whisper failed: {last}")

    def unload(self):
        """Free the model (GPU memory) - used after a long transcription with a big model."""
        self.model = None
        import gc
        gc.collect()


_transcribers = {}


def get_transcriber(cfg, log, model=None):
    """One Transcriber per model name (the verifier uses a small one, generation a bigger one)."""
    name = model or cfg.get("verify", "whisper_model", "small")
    tr = _transcribers.get(name)
    if tr is None:
        tr = _transcribers[name] = Transcriber(cfg, log, name)
    return tr


def unload_transcribers():
    """Free all cached Whisper models when a run pauses, stops, or finishes."""
    for tr in _transcribers.values():
        tr.unload()


def loaded_models():
    """[(name, device, compute)] of every Whisper model now resident in memory.

    Only reads the cache, so it is safe from any thread and needs no
    faster-whisper install. A model is resident from the moment a run loads it
    until it is unloaded - between videos, while paused, or when the run ends.
    """
    return [(t.model_name, t.device, t.compute)
            for t in list(_transcribers.values()) if t.model is not None]


# ----------------------------------------------------------------------------- text tier
def norm_text(t):
    t = unicodedata.normalize("NFKC", t).casefold()
    t = re.sub(r"[^\w\s]|_", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.replace(" ", "") if CJK_RE.search(t) else t


def text_ratio(sub_text, heard):
    from rapidfuzz import fuzz
    a, b = norm_text(sub_text), norm_text(heard)
    return fuzz.partial_ratio(a, b) / 100 if a and b else 0.0


def caps_ratio(cues):
    texts = [c.text for c in cues if sum(ch.isalpha() for ch in c.text) > 3]
    return sum(1 for t in texts if t.upper() == t) / len(texts) if texts else 0.0


def good_line(c, min_words, allow_caps=False):
    t = c.text.strip().lstrip("-– ").strip()
    if not t or SFX_RE.search(t):
        return False
    letters = [ch for ch in t if ch.isalpha()]
    if not allow_caps and len(letters) > 3 and t.upper() == t:
        return False          # ALL CAPS inside a normal subtitle = sound effect / sign
    dur = c.end - c.start
    if dur < 1.5 or dur > 8.0:
        return False
    if CJK_RE.search(t):
        return len(t) >= min_words + 2
    return len(t.split()) >= min_words


def choose_lines(cues, target, n, min_words):
    """Nearest dialogue lines to `target` seconds, at least 10 s apart (different scenes)."""
    allow_caps = caps_ratio(cues) > 0.5               # the whole subtitle is upper-case: that's just its style
    pool = sorted((c for c in cues if good_line(c, min_words, allow_caps)),
                  key=lambda c: abs(c.start - target))
    out = []
    for c in pool:
        if all(abs(c.start - o.start) >= 10 for o in out):
            out.append(c)
        if len(out) >= n:
            break
    return out


def _text_tier(job, cues, lang, total, pad, cfg, ctl, log, need_audio_lang):
    tr = get_transcriber(cfg, log)
    fracs = cfg.get("verify", "checkpoints", [0.25, 0.85])
    attempts = int(cfg.get("verify", "attempts", 3))
    min_ratio = float(cfg.get("verify", "min_ratio", 0.6))
    min_words = int(cfg.get("verify", "min_words", 6))
    parts, conclusive = [], 0
    for frac in fracs:
        lines = choose_lines(cues, frac * total, attempts, min_words)
        if not lines:
            parts.append(f"{int(frac * 100)}%: no usable dialogue line")
            continue
        if need_audio_lang and job.audio_lang is None:          # detect once, on real dialogue
            mid = (lines[0].start + lines[0].end) / 2
            _, info = tr.transcribe(read_clip(job.wav, mid - 15, mid + 15), None)
            prob = getattr(info, "language_probability", 0) or 0
            job.audio_lang = (getattr(info, "language", None) if prob >= 0.6 else "?")
            log(f"  audio language detected: {job.audio_lang} ({prob:.2f})")
            if job.audio_lang not in (lang, "?"):      # '?' = Whisper was not sure: assume the subtitle's language
                return None            # caller falls back to the timing tier
        best, heard_any, passed = 0.0, False, False
        sample = ""
        for c in lines:
            ctl.checkpoint()
            heard, _ = tr.transcribe(read_clip(job.wav, c.start - pad, c.end + pad), lang)
            if not heard:
                continue
            heard_any = True
            r = text_ratio(c.text, heard)
            if r > best:
                best, sample = r, f"'{c.text[:50]}' vs '{heard[:50]}'"
            if r >= min_ratio:
                passed = True
                break
        conclusive += 1
        label = f"{int(frac * 100)}%"
        if not heard_any:
            return VerifyResult("fail", "text", f"{label}: no speech heard at any of {len(lines)} lines",
                                f"no speech where the subtitle has dialogue (at {label})")
        parts.append(f"{label}: {best:.2f}")
        if not passed:
            return VerifyResult("fail", "text", "; ".join(parts) + f" [{sample}]",
                                f"text mismatch at {label} (best {best:.2f} < {min_ratio:.2f})")
    if conclusive == 0:
        return VerifyResult("skipped", "text", "; ".join(parts))
    return VerifyResult("pass", "text", "; ".join(parts))


# ----------------------------------------------------------------------------- timing tier
def _precision(prefix, cues, shift, n):
    sp = tot = 0
    for c in cues:
        a, b = int((c.start + shift) / FRAME), int((c.end + shift) / FRAME)
        if a < 0 or b > n or b <= a:
            continue
        sp += int(prefix[b] - prefix[a])
        tot += b - a
    return sp / tot if tot else None


def _timing_tier(job, cues, total, cfg, ctl, log):
    """Median of per-window z-scores (phi at shift 0 vs the same subtitle shifted 9-90 s).
    A single bad window (music / saturated VAD) must not reject a good subtitle."""
    import numpy as np  # noqa: F401
    positions = cfg.get("verify", "timing_positions", [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95])
    min_z = float(cfg.get("verify", "timing_min_z", 2.5))
    min_share = float(cfg.get("verify", "timing_min_share", 0.5))
    if job.mask is None:
        job.log("  detecting speech (once per video)…")
        job.mask = speech_mask(job.wav, cfg.get("verify", "vad_aggressiveness", 2), ctl)
    zs = []
    for frac in positions:
        center, half = frac * total, 180.0
        near = [c for c in cues if abs(c.start - center) <= half + 100]
        win = [c for c in near if center - half <= c.start <= center + half
               and c.end - c.start >= 0.5 and c.text]
        if len(win) < 8:
            continue
        phi0 = _phi(job.mask, near, center, half, 0.0)
        phis = [p for p in (_phi(job.mask, near, center, half, s) for s in FINE_SHIFTS)
                if p is not None]
        if phi0 is None or len(phis) < 5:
            continue
        zs.append((frac, (phi0 - statistics.mean(phis)) / (statistics.pstdev(phis) or 1e-6)))
    if len(zs) < 3:
        return VerifyResult("skipped", "timing", f"only {len(zs)} usable window(s)")
    med = statistics.median(z for _, z in zs)
    good = sum(1 for _, z in zs if z >= 2.0)
    detail = (f"median z {med:+.1f}, {good}/{len(zs)} windows >= 2  ["
              + " ".join(f"{int(f * 100)}%:{z:+.1f}" for f, z in zs) + "]")
    if med >= min_z and good / len(zs) >= min_share:
        return VerifyResult("pass", "timing", detail)
    return VerifyResult("fail", "timing", detail,
                        f"timing does not match the audio (median z {med:+.1f}, {good}/{len(zs)} windows)")


FINE_SHIFTS = (-90, -75, -60, -48, -39, -30, -24, -18, -13, -9, 9, 13, 18, 24, 30, 39, 48, 60, 75, 90)


def _phi(mask, cues, center, half, shift):
    """Correlation between 'a cue is on screen' and 'speech detected' in one window."""
    import numpy as np
    a, b = int((center - half) / FRAME), int((center + half) / FRAME)
    a, b = max(0, a), min(len(mask), b)
    if b - a < 100:
        return None
    s = np.zeros(b - a, dtype=bool)
    for c in cues:
        x, y = int((c.start + shift) / FRAME) - a, int((c.end + shift) / FRAME) - a
        if y > 0 and x < b - a:
            s[max(0, x):min(b - a, y)] = True
    v = mask[a:b]
    if s.std() == 0 or v.std() == 0:
        return None
    return float(np.corrcoef(s, v)[0, 1])


def timing_report(job, cues, total, cfg, ctl, aggressiveness=(1, 2, 3)):
    """Calibration table (used by syncdiag): per VAD setting and per position in the video."""
    import numpy as np
    rows = []
    for agg in aggressiveness:
        mask = speech_mask(job.wav, agg, ctl)
        n = len(mask)
        prefix = np.concatenate(([0], np.cumsum(mask)))
        for frac in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95):
            center, half = frac * total, 180.0
            win = [c for c in cues if center - half <= c.start <= center + half
                   and c.end - c.start >= 0.5 and c.text]
            if len(win) < 8:
                continue
            near = [c for c in cues if abs(c.start - center) <= half + 100]
            p0 = _precision(prefix, win, 0.0, n)
            nulls = [p for p in (_precision(prefix, win, s, n) for s in FINE_SHIFTS) if p is not None]
            phi0 = _phi(mask, near, center, half, 0.0)
            phis = [p for p in (_phi(mask, near, center, half, s) for s in FINE_SHIFTS) if p is not None]
            if p0 is None or not nulls or phi0 is None or len(phis) < 5:
                continue
            sd = statistics.pstdev(phis) or 1e-6
            rows.append(dict(agg=agg, pos=int(frac * 100), cues=len(win), p0=p0,
                             null=statistics.median(nulls), gain=p0 - statistics.median(nulls),
                             phi0=phi0, phi_null=statistics.mean(phis),
                             z=(phi0 - statistics.mean(phis)) / sd))
    return rows


# ----------------------------------------------------------------------------- entry point
def verify_candidate(job, content, ext, lang, synced, cfg, ctl, log, force_tier=None):
    """Decide the tier, run it, return a VerifyResult. Never raises for 'cannot verify'."""
    cues = parse_cues(content, ext)
    if not cues:
        return VerifyResult("skipped", "", "format not supported for verification")
    duration = job.probe.duration if job.probe else None
    total = duration or max(c.end for c in cues)
    texts = [str(x).lower() for x in cfg.get("verify", "text_match_languages", ["en"])]
    tier = force_tier
    if tier is None:
        tier = "text" if lang in texts else "timing"
        if tier == "text" and job.audio_lang is None and job.probe:
            track = next((a for a in job.probe.audio if a.default), None) or \
                    (job.probe.audio[0] if job.probe.audio else None)
            if track and track.lang:
                job.audio_lang = track.lang
        if tier == "text" and job.audio_lang not in (None, "?", lang):
            tier = "timing"                    # e.g. English subs on Japanese audio
    try:
        if tier == "text":
            pad = float(cfg.get("verify", "clip_pad_seconds", 1.5)) + (0 if synced else 3.5)
            res = _text_tier(job, cues, lang, total, pad, cfg, ctl, log,
                             need_audio_lang=(job.audio_lang is None and force_tier is None))
            if res is None:                    # audio language turned out different
                tier = "timing"
            else:
                return res
        if not synced and force_tier is None:
            return VerifyResult("skipped", "timing", "not synced, so timing cannot be judged")
        return _timing_tier(job, cues, total, cfg, ctl, log)
    except StopRequested:
        raise
    except (SubfetchError, ImportError) as e:
        return VerifyResult("skipped", tier, f"verification unavailable: {e}")


# ----------------------------------------------------------------------------- rescue
@dataclass
class Rescue:
    content: bytes
    label: str
    coverage: float = 0.0
    n_dropped: int = 0
    residual: float = 0.0      # 90th percentile of how far lines moved (seconds, lead-in excluded)
    cuts: int = 0              # jumps of more than 2 s between neighbouring lines
