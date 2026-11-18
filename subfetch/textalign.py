"""Re-time a subtitle LINE BY LINE from what is actually said in the audio.

Used only as a rescue, when plain sync (ffsubsync: one offset + one scale for the whole file) cannot
align a subtitle whose text is nevertheless right - typically a different edit of the episode (a TV cut
with commercial breaks, scenes trimmed or added). A time map cannot describe that; the text can:

  1. the audio is transcribed once (word timestamps; see transcribe.get_transcript),
  2. runs of three words that occur in both the subtitle and the transcript are paired up (rare
     trigrams only), and the longest consistent, in-order chain of pairs is kept (patience-diff style),
  3. lone pairs that disagree with both neighbours are dropped as chance matches,
  4. every subtitle line that has matched words takes its time from them; the lines in between take
     the shift of their neighbours - or, where the two neighbours disagree (a cut), the shift of the
     nearer one if the line still fits between them, and are DROPPED if it does not (the line belongs
     to a scene that is not in this video).

Pure functions (no audio, no Whisper): unit-tested with synthetic transcripts.
"""
import re
import statistics
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field

from .subparse import fix_overlaps, retime_cues
from .verify import Rescue, norm_text

_SOUND = re.compile(r"\[[^\]]*\]|\([^)]*\)|[♪♫][^♪♫]*[♪♫]?")
_SPEAKER = re.compile(r"^\s*[A-Z][A-Z0-9 .'-]{1,22}:\s*")
GRAM = 3                 # words that must match in a row
MAX_OCCURRENCES = 4      # a trigram this common ("i don't know") says nothing about position
OUTLIER_SECONDS = 3.0


def sub_tokens(text):
    """Words of a subtitle line that can be heard: no [sound cues], (asides), ♪ lyrics or 'NAME:' labels."""
    t = _SPEAKER.sub("", _SOUND.sub(" ", text))
    return norm_text(t).split()


def asr_tokens(words):
    """[(start, end, word)] -> [(token, start, end)]"""
    out = []
    for s, e, w in words:
        for tok in norm_text(w).split():
            out.append((tok, s, e))
    return out


def _lis(pairs):
    """Longest chain with i and j both strictly increasing. pairs: [(i, j)] -> [(i, j)]"""
    pairs = sorted(pairs, key=lambda p: (p[0], -p[1]))
    tails, tail_idx, parent = [], [], [-1] * len(pairs)
    for k, (_, j) in enumerate(pairs):
        pos = bisect_left(tails, j)
        if pos == len(tails):
            tails.append(j)
            tail_idx.append(k)
        else:
            tails[pos], tail_idx[pos] = j, k
        parent[k] = tail_idx[pos - 1] if pos else -1
    out, k = [], tail_idx[-1] if tail_idx else -1
    while k != -1:
        out.append(pairs[k])
        k = parent[k]
    return out[::-1]


@dataclass
class Aligned:
    times: list                       # per cue: (start, end) or None (dropped)
    n_cues: int
    matched_cues: int
    dropped: int
    coverage: float                   # share of the subtitle's words found in the audio, in order
    shifts: list = field(default_factory=list)
    detail: str = ""

    @property
    def cuts(self):
        return sum(1 for a, b in zip(self.shifts, self.shifts[1:]) if abs(a - b) > 2.0)


def align_cues(cues, words, lead=0.15):
    """cues: [Cue]; words: [(start, end, word)] from the transcript. -> Aligned (never None; judge by
    .coverage)."""
    S = []                                         # (token, cue index, position in cue)
    ntok = []
    for ci, c in enumerate(cues):
        toks = sub_tokens(c.text)
        ntok.append(len(toks))
        S += [(t, ci, k) for k, t in enumerate(toks)]
    A = asr_tokens(words)
    n_cues = len(cues)
    if len(S) < GRAM or len(A) < GRAM:
        return Aligned([None] * n_cues, n_cues, 0, n_cues, 0.0, detail="nothing to align")

    # rare trigrams of the transcript -> positions
    index = defaultdict(list)
    for j in range(len(A) - GRAM + 1):
        index[tuple(A[j + g][0] for g in range(GRAM))].append(j)
    pairs = []
    for i in range(len(S) - GRAM + 1):
        occ = index.get(tuple(S[i + g][0] for g in range(GRAM)))
        if occ and len(occ) <= MAX_OCCURRENCES:
            pairs += [(i, j) for j in occ]
    chain = _lis(pairs)

    def sub_time(i):                               # where the subtitle itself puts token i
        _, ci, k = S[i]
        c = cues[ci]
        return c.start + (k / max(1, ntok[ci])) * (c.end - c.start)

    # chance matches: a pair that disagrees with BOTH sides while the two sides agree
    shifts = [A[j][1] - sub_time(i) for i, j in chain]
    keep = []
    for n, (pair, s) in enumerate(zip(chain, shifts)):
        before = [x for x, _ in zip(reversed([sh for sh, _ in keep]), range(3))]
        after = shifts[n + 1:n + 4]
        if before and after:
            mb, ma = statistics.median(before), statistics.median(after)
            if abs(s - mb) > OUTLIER_SECONDS and abs(s - ma) > OUTLIER_SECONDS and abs(mb - ma) <= OUTLIER_SECONDS:
                continue
        keep.append((s, pair))

    # expand each trigram to its words
    tok_match = {}                                 # subtitle token index -> transcript token index
    for _, (i, j) in keep:
        for g in range(GRAM):
            tok_match[i + g] = j + g
    per_cue = defaultdict(list)                    # cue -> [(position in cue, transcript index)]
    for i, j in tok_match.items():
        per_cue[S[i][1]].append((S[i][2], j))
    coverage = len(tok_match) / len(S)

    placed = {}
    for ci, found in per_cue.items():
        c = cues[ci]
        n = ntok[ci]
        if len(found) < min(2, n):
            continue                               # one stray word of a line is not evidence
        found.sort()
        k0, j0 = found[0]
        dur = max(0.5, c.end - c.start)
        start = A[j0][1] - min(4.0, (k0 / max(1, n)) * dur)
        k1, j1 = found[-1]
        end = A[j1][2] if k1 == n - 1 else start + dur
        if end - start < 0.5:
            end = start + dur
        placed[ci] = (start - lead, end)

    # the lines in between
    times, last_end = [None] * n_cues, -1e9
    matched_idx = sorted(placed)
    for ci in range(n_cues):
        c = cues[ci]
        if ci in placed:
            times[ci] = placed[ci]
            last_end = placed[ci][1]
            continue
        p = next((m for m in reversed(matched_idx) if m < ci), None)
        q = next((m for m in matched_idx if m > ci), None)
        sp = placed[p][0] + lead - cues[p].start if p is not None else None
        sq = placed[q][0] + lead - cues[q].start if q is not None else None
        if p is not None and q is not None and abs(sp - sq) <= 2.0:
            span = max(1e-6, cues[q].start - cues[p].start)
            cand = [sp + (sq - sp) * (c.start - cues[p].start) / span]
        elif p is not None and q is not None:      # a cut lies between them: the nearer neighbour decides
            cand = [sp, sq] if (ci - p) <= (q - ci) else [sq, sp]
        else:
            cand = [x for x in (sp, sq) if x is not None]
        nxt = placed[q][0] if q is not None else 1e9
        for s in cand:
            ns, ne = c.start + s, c.end + s
            if ns >= last_end - 0.05 and ne <= nxt + 0.05:
                times[ci] = (ns, ne)
                last_end = ne
                break

    live = [k for k, t in enumerate(times) if t is not None]
    fixed = fix_overlaps([times[k] for k in live])
    for k, t in zip(live, fixed):
        times[k] = t
    ys = [times[k][0] - cues[k].start for k in live]
    al = Aligned(times, n_cues, len(placed), n_cues - len(live), coverage, ys)
    if ys:
        al.detail = (f"re-timed from speech: {len(placed)} of {n_cues} lines matched "
                     f"({coverage:.0%} of the words), {al.dropped} dropped, "
                     f"offsets {min(ys):+.1f}..{max(ys):+.1f}s" + (f", {al.cuts} cut(s)" if al.cuts else ""))
    return al


def rescue_alignment(job, content, ext, cues, lang, cfg, ctl, log, stage=lambda m: None):
    """A subtitle ffsubsync cannot align (a different cut, commercial breaks, a wrong offset beyond its
    window) may still be the RIGHT text. Transcribe the audio once (cached), align the subtitle to it
    line by line and re-time every line. -> Rescue or None (text does not match / not applicable)."""
    if not cfg.get("anchors", "enabled", True):
        return None
    texts = [str(x).lower() for x in cfg.get("verify", "text_match_languages", ["en"])]
    if lang not in texts or not cues or job.audio_ref(stage) is None:
        return None
    if job.audio_lang is None and job.probe:
        tr_ = next((t for t in job.probe.audio if t.default), None) or (job.probe.audio[0] if job.probe.audio else None)
        if tr_ and tr_.lang:
            job.audio_lang = tr_.lang
    if job.audio_lang not in (None, "?", lang):
        return None
    from .transcribe import get_transcript
    segs = get_transcript(job, lang, "transcribe", cfg, ctl, log, stage)
    words = [w for s in segs for w in s[3]]
    stage("Aligning the subtitle to the speech…")
    al = align_cues(cues, words, lead=float(cfg.get("anchors", "lead", 0.15)))
    need = float(cfg.get("anchors", "min_coverage", 0.30))
    if al.coverage < need or al.matched_cues < 5:
        log(f"  text alignment: only {al.coverage:.0%} of the subtitle's words are in the audio "
            f"(need {need:.0%}) - this is a different subtitle")
        return None
    log("  " + al.detail)
    times = al.times
    new = retime_cues(content, ext, lambda i, s, e: times[i] if i < len(times) else None)
    lead = float(cfg.get("anchors", "lead", 0.15))
    moved = sorted(abs(y + lead) for y in al.shifts)
    resid = moved[int(0.9 * (len(moved) - 1))] if moved else 0.0
    return Rescue(new, al.detail, al.coverage, al.dropped, resid, al.cuts)
