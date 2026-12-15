"""Generate a subtitle from the video's own audio with Whisper.

A last-resort fallback (and a per-video button): when no provider has a usable subtitle you still get
one, perfectly in sync because it is built from the audio. It is a machine transcription - names and
jargon are sometimes misspelled and there are no [sound effect] cues - so it is saved as
    Movie.en.whisper.srt
and replaced automatically as soon as a real subtitle is found.

Pipeline: audio (already extracted once per video) -> faster-whisper with word timestamps + VAD ->
words grouped into cues (max 2 lines x 42 chars, max ~6.5 s, split at pauses / sentence ends)
-> SRT.
"""
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .errors import SubfetchError
from .files import generated_path, quarantine
from .subparse import write_srt
from .verify import get_transcriber, norm_text, read_clip

SENTENCE_END = re.compile(r"[.!?…]['\")\]]*$")
# phrases Whisper invents on silence / music (compared after norm_text: lower case, punctuation -> space)
HALLUCINATIONS = {
    "thanks for watching", "thank you for watching", "please subscribe", "like and subscribe",
    "see you in the next video", "transcribed by", "you",
}
HALLUCINATION_PARTS = ("amara org", "subtitles by", "subscribe to", "captions by", "www ")


@dataclass
class GenResult:
    path: Path
    lang: str            # language of the generated text
    n_cues: int
    note: str
    seconds: float


# ----------------------------------------------------------------------------- cue building
def wrap_lines(text, width=42):
    """One line if it fits, else two lines split near the middle (never more than two)."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= width:
        return text
    best, best_score = None, None
    for m in re.finditer(" ", text):
        i = m.start()
        a, b = text[:i], text[i + 1:]
        over = max(0, len(a) - width) + max(0, len(b) - width)
        score = over * 10 + abs(len(a) - len(b)) - (4 if SENTENCE_END.search(a) or a.endswith(",") else 0)
        if best_score is None or score < best_score:
            best, best_score = i, score
    if best is None:
        return text
    return text[:best] + "\n" + text[best + 1:]


def _segment_words(seg):
    """Words with timestamps of one segment; if Whisper gave none, spread the text over the segment."""
    start, end, text, words = seg[0], seg[1], seg[2], seg[3]
    words = [w for w in words if w[2]]
    if words:
        return words
    toks = text.split()
    if not toks:
        return []
    total = max(1, sum(len(t) for t in toks))
    out, t = [], start
    for tok in toks:
        d = (end - start) * len(tok) / total
        out.append((t, t + d, tok))
        t += d
    return out


def _is_noise(seg):
    text = seg[2]
    if not text.strip():
        return True
    n = norm_text(text)
    if n in HALLUCINATIONS or any(p in n for p in HALLUCINATION_PARTS):
        return True
    no_speech, logprob = (seg[4], seg[5]) if len(seg) >= 6 else (0.0, 0.0)
    return no_speech > 0.85 and logprob < -0.8


def build_cues(segments, max_chars=42, max_dur=6.5, max_gap=0.8, min_dur=0.8, lead_in=0.0):
    """segments: [(start, end, text, [(s, e, word)], no_speech_prob, avg_logprob)]
    -> [(start, end, text_with_newline)].  lead_in: show each cue this many seconds before Whisper's
    word onset (word timestamps tend to lag the real onset a little), never into the previous cue."""
    words = []
    for seg in segments:
        if not _is_noise(seg):
            words += _segment_words(seg)
    groups, cur = [], []

    def flush():
        if cur:
            groups.append(list(cur))
            cur.clear()

    for w in words:
        if cur:
            text_len = len(" ".join(x[2] for x in cur)) + 1 + len(w[2])
            prev = cur[-1]
            if (text_len > 2 * max_chars or w[1] - cur[0][0] > max_dur or w[0] - prev[1] > max_gap
                    or (SENTENCE_END.search(prev[2]) and text_len > 0.55 * max_chars)):
                flush()
        cur.append(w)
    flush()

    cues = []
    for i, g in enumerate(groups):
        text = wrap_lines(" ".join(x[2] for x in g), max_chars)
        start, end = g[0][0], g[-1][1]
        flat = text.replace("\n", " ")
        nxt = groups[i + 1][0][0] if i + 1 < len(groups) else float("inf")
        need = max(min_dur, len(flat) / 17.0)                 # comfortable reading speed
        end = max(end, min(start + need, nxt - 0.04))
        end = min(end, start + max_dur + 1.0)
        if end <= start:
            end = start + min_dur
        if lead_in:
            start = max(0.0, start - lead_in)
            if cues and cues[-1][1] > start - 0.04:
                prev = cues[-1]
                trimmed = start - 0.04
                if trimmed - prev[0] >= 0.4:                  # the previous cue gives way a little
                    cues[-1] = (prev[0], round(trimmed, 3), prev[2])
                else:                                         # too tight: no lead-in for this one
                    start = prev[1] + 0.04
        cues.append((round(start, 3), round(end, 3), text))
    # a stuck decoder repeats one line over and over: keep at most two in a row
    out, run = [], 0
    for c in cues:
        if out and norm_text(out[-1][2]) == norm_text(c[2]):
            run += 1
            if run >= 2:
                continue
        else:
            run = 0
        out.append(c)
    return out


# ----------------------------------------------------------------------------- generation
def estimate_minutes(duration_s, model, device="cuda"):
    """Very rough wall-clock estimate for the confirmation dialog (GTX 1660 Ti class GPU)."""
    gpu = {"tiny": 40, "base": 30, "small": 15, "medium": 6, "large-v3": 2.2, "large-v2": 2.2, "large": 2.2}
    speed = gpu.get(model, 6)
    if device == "cpu":
        speed = speed / 6
    return duration_s / speed / 60


def _overlap(a0, a1, segs):
    """Fraction of [a0, a1] that is covered by the segments."""
    cov = sum(max(0.0, min(a1, s[1]) - max(a0, s[0])) for s in segs)
    return cov / max(1e-6, a1 - a0)


def _extends(h, m):
    """The head pass heard MORE at the start of the same sentence: it begins clearly earlier than the
    main-pass segment, is longer, and still contains its text ('surface contact bearing 0 4 0 speed 20'
    vs the main pass's '4 0 speed 20')."""
    if h[0] > m[0] - 0.8 or len(h[2].split()) <= len(m[2].split()):
        return False
    hn, mn = norm_text(h[2]), norm_text(m[2])
    if not mn:
        return False
    if mn in hn:
        return True
    try:
        from rapidfuzz import fuzz
        return fuzz.partial_ratio(mn, hn) >= 85
    except ImportError:
        import difflib
        sm = difflib.SequenceMatcher(None, mn, hn)
        return sum(b.size for b in sm.get_matching_blocks()) / len(mn) >= 0.85


def add_missed_speech(main, head, window):
    """The first minutes are where Whisper most often loses speech (title music under dialogue, a
    speech detector that opens late). `head` is a second pass over the opening WITHOUT the detector:
    keep what it heard that the main pass did not, and where it heard the START of a sentence that the
    main pass only caught from the middle, take its longer version. Confident, real-looking only.
    -> (main + extra segments in time order, number of changes)"""
    main = list(main)
    extra, changed = [], 0
    for s in head:
        words = s[2].split()
        if s[0] >= window or len(words) < 2 or _is_noise(s):
            continue
        no_speech, logprob = (s[4], s[5]) if len(s) >= 6 else (0.0, 0.0)
        if no_speech > 0.5 or logprob < -0.9:
            continue
        longer = next((k for k, m in enumerate(main) if abs(m[1] - s[1]) < 4.0 and _extends(s, m)), None)
        if longer is not None:
            main[longer] = s
            changed += 1
            continue
        if _overlap(s[0], s[1], main) > 0.3:
            continue
        if any(norm_text(s[2]) == norm_text(m[2]) and abs(m[0] - s[0]) < 15 for m in main):
            continue
        extra.append(s)
    return sorted(main + extra, key=lambda s: s[0]), len(extra) + changed


# ----------------------------------------------------------------------------- the transcript (cached)
TRANSCRIPT_VERSION = "v1"


def _transcript_path(job, cfg, model, spoken, task):
    import hashlib
    try:
        st = job.media.path.stat()
        ident = f"{job.media.path}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        ident = str(job.media.path)
    key = hashlib.sha1(f"{ident}|{model}|{spoken}|{task}|{TRANSCRIPT_VERSION}".encode()).hexdigest()
    return Path(cfg.path).parent / "transcripts" / f"{key}.json"


def get_transcript(job, spoken, task, cfg, ctl, log, stage):
    """Whisper transcript of the whole video with word timestamps: [(start, end, text, words, nsp, lp)].
    Computed once per video and kept on disk (config folder / transcripts), so the first candidate pays
    the minutes and every later use (more candidates, the Generate button, a re-check) is instant."""
    import json
    model = cfg.get("transcribe", "whisper_model", "medium")
    memo = job.__dict__.setdefault("transcripts", {})
    mkey = (model, spoken, task)
    if mkey in memo:
        return memo[mkey]
    path = _transcript_path(job, cfg, model, spoken, task)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        segs = [(s[0], s[1], s[2], [tuple(w) for w in s[3]], s[4], s[5]) for s in data["segments"]]
        if segs:
            log(f"  using the saved Whisper transcript ({len(segs)} segments)")
            memo[mkey] = segs
            return segs
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        pass
    wav = job.audio_ref(stage)
    if wav is None:
        raise SubfetchError("no audio could be extracted from this video")
    tr = get_transcriber(cfg, log, model)
    total = (job.probe.duration if job.probe and job.probe.duration else 0) or 0
    log(f"[{job.media.label}] transcribing with Whisper '{model}' (once; saved for later) - "
        f"about {estimate_minutes(total, model, tr.device):.0f} min…")
    last = {"v": -1}

    def progress(frac):
        pct = int(frac * 100)
        if pct != last["v"]:
            last["v"] = pct
            stage(f"Transcribing {pct}%…")

    stage("Transcribing 0%…")
    t0 = time.monotonic()
    try:
        segs, _ = tr.generate(str(wav), spoken, task, progress, ctl)
        window = float(cfg.get("transcribe", "head_seconds", 150))
        if cfg.get("transcribe", "head_pass", True) and window > 0:
            stage("Checking the opening…")
            head, _ = tr.generate(read_clip(wav, 0, window), spoken, task, None, ctl, vad=False)
            segs, added = add_missed_speech(segs, head, window)
            if added:
                log(f"  opening check: recovered/extended {added} line(s) the first pass missed")
    finally:
        if cfg.get("transcribe", "unload_after", True) or ctl.stopped:
            tr.unload()
    log(f"  transcribed in {(time.monotonic() - t0) / 60:.1f} min")
    memo[mkey] = segs
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"segments": segs}), encoding="utf-8")
    except OSError as e:
        log(f"  (could not save the transcript: {e})")
    return segs


def _detect_language(job, tr, total, log):
    """Audio language: the mkv tag if there is one, else Whisper's guess on 30 s of real speech."""
    if job.audio_lang and job.audio_lang != "?":
        return job.audio_lang
    for frac in (0.25, 0.5, 0.7):
        mid = frac * total
        _, info = tr.transcribe(read_clip(job.wav, mid - 15, mid + 15), None)
        prob = getattr(info, "language_probability", 0) or 0
        lang = getattr(info, "language", None)
        if lang and prob >= 0.6:
            job.audio_lang = lang
            log(f"  audio language detected: {lang} ({prob:.2f})")
            return lang
    return None


def generate_subtitle(job, lang, cfg, ctl, log, stage):
    """Transcribe the whole video and write Movie.<lang>.whisper.srt. -> GenResult.
    lang = the language that is wanted. Audio in that language is transcribed; English is wanted from
    foreign audio -> Whisper translates. Whisper cannot translate into non-English target languages."""
    wav = job.audio_ref(stage)
    if wav is None:
        raise SubfetchError("no audio could be extracted from this video")
    model = cfg.get("transcribe", "whisper_model", "medium")
    tr = get_transcriber(cfg, log, model)
    total = (job.probe.duration if job.probe and job.probe.duration else 0) or 0
    if not total:
        import wave
        with wave.open(str(wav), "rb") as w:
            total = w.getnframes() / w.getframerate()
    stage("Detecting language…")
    audio_lang = _detect_language(job, tr, total, log)
    task, spoken, out_lang, note = "transcribe", audio_lang, lang, ""
    if audio_lang is None:
        spoken, out_lang = None, lang                       # let Whisper decide
    elif audio_lang != lang:
        if lang == "en":
            task, note = "translate", f"translated from {audio_lang}"
        else:
            raise SubfetchError(
                f"Whisper can translate into English, but not into [{lang}] "
                f"(audio language detected as [{audio_lang}])")
    log(f"[{job.media.label}] generating a subtitle with Whisper '{model}' ({task}, audio {audio_lang or '?'})")
    t0 = time.monotonic()
    segs = get_transcript(job, spoken, task, cfg, ctl, log, stage)
    width = int(cfg.get("transcribe", "max_line_chars", 42))
    cues = build_cues(segs, max_chars=width, lead_in=float(cfg.get("transcribe", "lead_in", 0.25)))
    if len(cues) < int(cfg.get("checks", "min_cues", 20)):
        raise SubfetchError(f"Whisper found too little speech ({len(cues)} lines)")
    out = generated_path(job.media.path, out_lang)
    if out.exists():
        job.quarantine(out)
    out.write_bytes(write_srt(cues))
    secs = time.monotonic() - t0
    log(f"  wrote {out.name} ({len(cues)} lines, {secs / 60:.1f} min)")
    return GenResult(out, out_lang, len(cues),
                     f"Whisper {model}, {len(cues)} lines" + (f", {note}" if note else ""), secs)


def retire_generated(media_path, lang, root, folder, log):
    """A real subtitle for `lang` was saved: move the Whisper fallback for that language to removed/."""
    from .subs import list_external
    moved = []
    for ex in list_external(media_path):
        if ex.generated and ex.lang == lang:
            dest = quarantine(ex.path, root, folder)
            if dest is not None:
                log(f"  moved generated {ex.path.name} -> {dest.parent.name}/{dest.name} (a real subtitle replaced it)")
                moved.append(ex.path)
    return moved