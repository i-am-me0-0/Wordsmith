"""Per-video pipelines.

process_video   1. check existing loose subtitles (results cached; unverifiable ones stay 'unchecked')
                2. resolve: re-time out-of-sync ones, move bad / redundant ones to removed/
                3. keep only the best verified subtitle per language (optional)
                4. fetch languages that are missing
process_replace manual 'Resolve marked' (when auto_resolve is off).
process_transcribe  generate a subtitle from the audio with Whisper (button, or automatic last resort)
process_manual  a subtitle the user picked / imported by hand: the same unpack -> sanity -> sync ->
                verify steps; on failure nothing is saved unless the user forces it.

Quality rules: a sync match score below `weak_ratio` is not a verdict by itself, it only means the
text/timing verification MUST pass. Only a negative score, a huge shift or a failed verification reject.
Nothing is ever deleted: files leave the video folder by being moved to <scanned folder>/removed/.
"""
import hashlib
import shutil
import tempfile
from dataclasses import dataclass
from functools import cmp_to_key
from pathlib import Path

from .audio import extract_audio, pick_audio, speech_mask
from .errors import ProviderDisabled, StopRequested, SubfetchError
from .files import final_path, quarantine, unpack_subtitle
from .localsync import local_resync
from .models import CheckResult, Result
from .search import search_all
from .status import summarize_checks
from .subparse import check_sanity, cue_signature, parse_cues
from .subs import list_external
from .transcribe import generate_subtitle, retire_generated
from .sync import SYNC_EXTS, evaluate, get_sync_command, sync_subtitle
from .textalign import rescue_alignment
from .verify import verify_candidate


class VideoJob:
    """Per-video scratch space. The audio is extracted once and reused for everything."""

    def __init__(self, media, probe, cfg, ctl, log, root=None):
        self.media, self.probe, self.cfg, self.ctl, self.log = media, probe, cfg, ctl, log
        self.root = Path(root) if root else media.path.parent
        self.tmp = Path(tempfile.mkdtemp(prefix="subfetch_"))
        self.wav, self._failed, self._n = None, False, 0
        self.mask = None             # speech mask, built once per video (timing check)
        self.audio_lang = None       # from the mkv tag or detected by whisper

    def audio_ref(self, stage):
        if self.wav is None and not self._failed:
            stage("Extracting audio…")
            self.log(f"[{self.media.label}] extracting audio (once per video)…")
            try:
                self.wav = extract_audio(self.media.path, pick_audio(self.probe),
                                         self.tmp / "audio.wav", self.cfg, self.ctl)
            except StopRequested:
                raise
            except SubfetchError as e:
                self.log(f"  {e}")
                self._failed = True
        return self.wav

    def quarantine(self, path):
        """Move a file into <scanned folder>/removed/... (never deletes)."""
        dest = quarantine(path, self.root, self.cfg.get("general", "removed_folder", "removed"))
        if dest is not None:
            self.log(f"  moved {Path(path).name} -> {dest.parent.name}/{dest.name}")
        return dest

    def scratch(self, ext):
        self._n += 1
        return self.tmp / f"work{self._n}{ext}"

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def _is_synced(note):
    """'synced +0.1s' is fine-aligned."""
    return note.startswith("synced")


def _aligned(so):
    """Timing is known to be good: synced by ffsubsync, or re-timed from the speech."""
    return _is_synced(so.note) or so.rescued


@dataclass
class SyncOutcome:
    content: bytes
    note: str = "not synced"
    reject: str | None = None
    offset: float | None = None
    ratio: float | None = None
    weak: bool = False          # match score below weak_ratio: verification must pass
    rescued: bool = False       # re-timed from the speech because plain sync could not align it
    detail: str = ""
    local: str = ""             # the parts of the subtitle had different timing and were re-timed separately


# ----------------------------------------------------------------------------- shared steps
def _local_step(job, outcome, ext, cfg, ctl, log, stage):
    """Part-by-part fine re-timing of an already synced subtitle (see localsync). Changes `outcome` in
    place when the parts disagree; never fails the subtitle."""
    if not cfg.get("sync", "local_resync", True) or ext not in SYNC_EXTS or job.wav is None:
        return outcome
    try:
        if job.mask is None:
            stage("Detecting speech…")
            log("  detecting speech (once per video)…")
            job.mask = speech_mask(job.wav, cfg.get("verify", "vad_aggressiveness", 2), ctl)
        cues = parse_cues(outcome.content, ext)
        if not cues:
            return outcome
        duration = job.probe.duration if job.probe and job.probe.duration else None
        fix = local_resync(job.mask, outcome.content, ext, cues, duration or max(c.end for c in cues), cfg, log)
    except StopRequested:
        raise
    except Exception as e:  # noqa: BLE001  (e.g. webrtcvad missing): the plain result stands
        log(f"  part-by-part check skipped: {type(e).__name__}: {e}")
        return outcome
    if fix is not None:
        outcome.content, outcome.local = fix.content, fix.detail
        log(f"  {fix.detail}")
    return outcome


def _rescue_step(job, content, ext, cues, lang, cfg, ctl, log, stage):
    """Re-time line by line from the speech (the text may still be right). -> SyncOutcome or None"""
    stage("Aligning to the speech…")
    log("  plain sync cannot align it - trying line-by-line alignment to the speech…")
    try:
        r = rescue_alignment(job, content, ext, cues, lang, cfg, ctl, log, stage)
    except StopRequested:
        raise
    except Exception as e:  # noqa: BLE001
        log(f"  alignment failed: {type(e).__name__}: {e}")
        return None
    if r is None:
        return None
    return _local_step(job, SyncOutcome(r.content, "re-timed from speech", None, 0.0, None, False, True, r.label),
                       ext, cfg, ctl, log, stage)


def _deep_step(job, out, ext, lang, cfg, ctl, log, stage):
    """Optional (sync.deep_check): even when plain sync looks fine, compare the subtitle line by line with
    the speech. One global shift cannot fix a subtitle that is right at the start and late later on
    (different cut, drift); this does. -> SyncOutcome to use instead, or None (leave it as synced)."""
    cues = parse_cues(out.content, ext)
    if not cues:
        return None
    stage("Aligning to the speech…")
    try:
        r = rescue_alignment(job, out.content, ext, cues, lang, cfg, ctl, log, stage)
    except StopRequested:
        raise
    except Exception as e:  # noqa: BLE001
        log(f"  deep check failed: {type(e).__name__}: {e}")
        return None
    if r is None:
        return None
    tol = float(cfg.get("sync", "deep_tolerance", 0.5))
    if r.residual <= tol and r.cuts == 0:
        log(f"  deep check: every line is within {r.residual:.2f}s of the speech - plain sync is right")
        return None
    log(f"  deep check: lines are off by up to {r.residual:.1f}s after plain sync - using line-by-line timing")
    return SyncOutcome(r.content, "re-timed from speech", None, out.offset, out.ratio, False, True,
                       f"{r.label}; plain sync had left it off by up to {r.residual:.1f}s")


def _sync_step(job, content, ext, cues, cfg, ctl, log, stage, lang=None):
    out = SyncOutcome(content)
    if not cfg.get("sync", "enabled", True) or ext not in SYNC_EXTS:
        return out
    cmd, why = get_sync_command(cfg)
    if not cmd:
        log(f"  (sync unavailable: {why})")
        return out
    ref = job.audio_ref(stage)
    if ref is None:
        return out
    stage("Syncing…")
    duration = job.probe.duration if job.probe else None
    src, dst = job.scratch(ext), job.scratch(ext)
    src.write_bytes(content)
    span = min(max(c.end for c in cues), duration or 1e9) if cues else None
    res = sync_subtitle(cmd, ref, src, dst, cfg, ctl, span)
    if not res.ok:
        log(f"  sync failed ({res.error[:160]}) - keeping the subtitle unsynced")
        return out
    info = (f"offset {res.offset:+.2f}s" if res.offset is not None else "offset ?") + \
           (f", scale {res.scale:.4f}" if res.scale is not None else "") + \
           (f", match {res.ratio:.2f}" if res.ratio is not None else ", match ?")
    log(f"  sync: {info}")
    out.offset, out.ratio = res.offset, res.ratio
    out.reject = evaluate(res, cfg)
    if out.reject:
        # plain sync cannot align it - but it may still be the right subtitle: try the audio anchors
        if lang:
            rescued = _rescue_step(job, content, ext, cues, lang, cfg, ctl, log, stage)
            if rescued is not None:
                return rescued
        return out
    out.weak = res.ratio is not None and res.ratio < float(cfg.get("sync", "weak_ratio", 0.10))
    out.content = dst.read_bytes()
    out.note = f"synced {res.offset:+.1f}s" if res.offset is not None else "synced"
    if lang and cfg.get("sync", "deep_check", False):
        deep = _deep_step(job, out, ext, lang, cfg, ctl, log, stage)
        if deep is not None:
            return _local_step(job, deep, ext, cfg, ctl, log, stage)
    return _local_step(job, out, ext, cfg, ctl, log, stage)


def _verify_step(job, content, ext, lang, synced, cfg, ctl, log, stage):
    """-> (note suffix, reject_reason, status)  status: pass | skip | off | fail"""
    if not cfg.get("verify", "enabled", True):
        return "", None, "off"
    if job.audio_ref(stage) is None:
        return ", unverified (no audio)", None, "skip"
    stage("Verifying…")
    vr = verify_candidate(job, content, ext, lang, synced, cfg, ctl, log)
    log(f"  verify ({vr.tier or '-'}): {vr.status} - {vr.detail}")
    if vr.status == "fail":
        return "", vr.reason, "fail"
    if vr.status == "pass":
        return f", verified ({vr.tier})", None, "pass"
    return ", unverified", None, "skip"


def _judge(job, content, ext, lang, cfg, ctl, log, stage):
    """Sanity -> sync -> verify for one subtitle. -> (SyncOutcome, vnote, vstatus, reject, cues)"""
    cues = parse_cues(content, ext)
    reject = check_sanity(cues, job.probe.duration if job.probe else None, cfg) if ext in SYNC_EXTS else None
    so = SyncOutcome(content)
    vnote, vstatus = "", "skip"
    if reject is None:
        so = _sync_step(job, content, ext, cues, cfg, ctl, log, stage, lang)
        reject = so.reject
    if reject is None:
        vnote, reject, vstatus = _verify_step(job, so.content, ext, lang, _is_synced(so.note),
                                              cfg, ctl, log, stage)
    if (reject and "text mismatch" in reject and not so.rescued and ext in SYNC_EXTS
            and cfg.get("anchors", "on_text_mismatch", True)):
        # synced fine-looking but the words do not line up: a different cut? try the line-by-line alignment
        so2 = _rescue_step(job, content, ext, cues, lang, cfg, ctl, log, stage)
        if so2 is not None:
            vnote2, reject2, vstatus2 = _verify_step(job, so2.content, ext, lang, True, cfg, ctl, log, stage)
            if reject2 is None:
                return so2, vnote2, vstatus2, None, cues
    if reject is None and so.weak and vstatus != "pass":
        reject = f"weak sync match ({so.ratio:.2f}) and it could not be verified"
    return so, vnote, vstatus, reject, cues


# ----------------------------------------------------------------------------- existing subs
def check_existing(job, ex, cfg, ctl, log, stage):
    media = job.media
    lang = ex.lang or (cfg.languages()[0] if str(cfg.get("external", "untagged", "target")) == "target"
                       else None)
    if lang is None:
        return CheckResult(ex.path, None, "unchecked", "language unknown (untagged)")
    ext = ex.path.suffix.lower()
    if ext not in SYNC_EXTS:
        return CheckResult(ex.path, lang, "unchecked", f"{ext} cannot be checked")
    log(f"[{media.label}] checking existing {ex.path.name} ({lang})")
    content = ex.path.read_bytes()
    so, vnote, vstatus, reject, cues = _judge(job, content, ext, lang, cfg, ctl, log, stage)
    n = len(cues)
    if reject and not reject.startswith("weak sync"):
        return CheckResult(ex.path, lang, "bad", reject, so.offset, so.ratio, n)
    synced = _aligned(so)
    verified = vstatus == "pass" or (vstatus == "off" and not so.weak)
    if reject or not verified or (cfg.get("sync", "enabled", True) and not synced):
        # something could not run / could not prove it: leave the file alone and say so
        why = reject or ", ".join(x for x in ([] if synced else [so.note]) +
                                  ([] if verified else [vnote.strip(", ") or "unverified"]))
        pre = f"offset {so.offset:+.1f}s, " if so.offset is not None else ""
        return CheckResult(ex.path, lang, "unchecked", pre + why, so.offset, so.ratio, n)
    if so.rescued:
        return CheckResult(ex.path, lang, "out_of_sync", so.detail + (f"; {so.local}" if so.local else ""),
                           so.offset, so.ratio, n)
    tol = float(cfg.get("external", "max_offset_ok", 0.25))
    if so.offset is not None and abs(so.offset) > tol:
        return CheckResult(ex.path, lang, "out_of_sync", f"{so.offset:+.1f}s" + (f"; {so.local}" if so.local else ""),
                           so.offset, so.ratio, n)
    if so.local:
        return CheckResult(ex.path, lang, "out_of_sync", so.local, so.offset, so.ratio, n)
    return CheckResult(ex.path, lang, "ok", so.note + vnote, so.offset, so.ratio, n)


def _store(checks, cr):
    if checks is not None and cr.status in ("ok", "bad", "out_of_sync"):
        checks.put(cr.path, cr.status, cr.detail, cr.offset, cr.ratio, cr.n_cues)


def fix_existing_sync(job, ex, cfg, ctl, log, stage, checks=None):
    """Re-time a subtitle that is the right one but out of sync. Original -> removed/.
    -> (ok, detail, CheckResult or None)"""
    ext = ex.path.suffix.lower()
    content = ex.path.read_bytes()
    cues = parse_cues(content, ext)
    lang = ex.lang or job.cfg.languages()[0]
    so = _sync_step(job, content, ext, cues, cfg, ctl, log, stage, lang)
    if so.reject or not _aligned(so):
        return False, so.reject or "sync tool unavailable", None
    note = (so.detail if so.rescued else so.note) + (f" ({so.local})" if so.local else "")
    job.quarantine(ex.path)                     # keep the original, in removed/
    ex.path.write_bytes(so.content)
    log(f"  re-timed {ex.path.name} ({note})")
    cr = CheckResult(ex.path, ex.lang, "ok", note, 0.0, so.ratio, len(cues))
    _store(checks, cr)
    return True, note, cr


# ----------------------------------------------------------------------------- fetching
def _fetch_language(job, lang, providers, cfg, ctl, log, stage, rejects, bad_sigs=(), checks=None):
    media = job.media
    prefer_hi = cfg.get("general", "prefer_hi", False)
    max_tries = int(cfg.get("general", "max_candidates_per_video", 8))
    by_name = {p.name: p for p in providers}
    tag = f"[{media.label}] [{lang}]"

    log(f"{tag} searching...")
    stage(f"Searching ({lang})…")
    cands = search_all(providers, media, lang, prefer_hi, ctl, log)
    if not cands:
        log(f"{tag} nothing found")
        return Result("Not found", detail=f"{lang}: no candidates")
    if rejects is not None:
        old = rejects.rejected(media.path, lang)
        skipped = [c for c in cands if rejects.cid(c) in old]
        if skipped:
            log(f"{tag} skipping {len(skipped)} previously rejected candidate(s)")
        cands = [c for c in cands if rejects.cid(c) not in old]
        if not cands:
            return Result("Failed", detail=f"{lang}: every candidate was rejected earlier")

    seen, evaluated, downloads, errors = set(bad_sigs), 0, 0, []
    for c in cands:
        if evaluated >= max_tries or downloads >= max_tries + 6:
            break
        p = by_name.get(c.provider)
        if p is None or not p.enabled:
            continue
        ctl.checkpoint()
        downloads += 1
        stage(f"Downloading {lang} ({evaluated + 1}/{min(max_tries, len(cands))})…")
        label = f"{c.provider} fit={c.fit} {'SDH ' if c.hi else ''}{c.name[:70]}"
        try:
            data = p.download(c, media)
            content, ext = unpack_subtitle(data, media)
            cues = parse_cues(content, ext)
            sig = cue_signature(cues) or hashlib.sha1(content).hexdigest()
            if sig in seen or hashlib.sha1(content).hexdigest() in seen:
                log(f"{tag} skip (same subtitle as one already tested): {label}")
                continue
            seen.add(sig)
            evaluated += 1
            log(f"{tag} try {evaluated}: {label}")
            so, vnote, vstatus, reject, _ = _judge(job, content, ext, lang, cfg, ctl, log, stage)
            if reject is not None:
                log(f"  REJECTED: {reject}")
                if rejects is not None and cfg.get("general", "remember_rejected", True):
                    rejects.add(media.path, lang, c)
                errors.append(reject)
                continue
            out = final_path(media.path, lang, ext)
            if out.exists():
                job.quarantine(out)
            out.write_bytes(so.content)
            retire_generated(media.path, lang, job.root, cfg.get("general", "removed_folder", "removed"), log)
        except StopRequested:
            raise
        except ProviderDisabled as e:
            p.disable(str(e))
            log(f"  {p.name}: DISABLED for this run - {e}")
            errors.append(str(e))
            continue
        except SubfetchError as e:
            log(f"  failed: {e}")
            errors.append(str(e))
            continue
        except Exception as e:  # noqa: BLE001
            log(f"  unexpected {type(e).__name__}: {e}")
            errors.append(str(e))
            continue
        full_note = ("SDH, " if c.hi else "") + (so.detail if so.rescued else so.note) + \
            (f" ({so.local})" if so.local else "") + vnote
        fully = vstatus == "pass" and (_aligned(so)
                                       or not cfg.get("sync", "enabled", True))
        if checks is not None and fully:
            checks.put(out, "ok", full_note, so.offset, so.ratio, len(cues))
        log(f"{tag} saved {out.name} ({full_note})")
        return Result(f"Done ({full_note})", out, candidates=cands, done_langs=[lang], note=full_note)
    return Result("Failed", detail=f"{lang}: " + "; ".join(errors[-3:]), candidates=cands)


# ----------------------------------------------------------------------------- resolving
def _bad_signatures(path):
    sigs = set()
    try:
        data = Path(path).read_bytes()
    except OSError:
        return sigs
    sigs.add(hashlib.sha1(data).hexdigest())
    sig = cue_signature(parse_cues(data, Path(path).suffix.lower()))
    if sig:
        sigs.add(sig)
    return sigs


def _resolve(job, problems, ok_langs, cfg, ctl, log, stage, checks):
    """problems: [(ExternalSub, CheckResult)] with status bad / out_of_sync.
    Per language:
      a good subtitle exists   -> bad / out-of-sync extras are moved to removed/
      only out-of-sync ones    -> re-time the closest one, move the rest
      only bad ones            -> move them all; the language is then 'missing' and gets fetched
    A language whose fix fails is left completely untouched.
    -> (messages, failures, handled_paths, refetch_languages, bad_signatures, new_ok_results)"""
    by_lang = {}
    for ex, cr in problems:
        by_lang.setdefault(cr.lang or cfg.languages()[0], []).append((ex, cr))
    msgs, fails, handled, refetch, bad_sigs, new_ok = [], [], [], [], set(), []
    for lang, items in by_lang.items():
        ctl.checkpoint()
        satisfied = lang in set(ok_langs)
        oos = sorted((i for i in items if i[1].status == "out_of_sync"),
                     key=lambda i: abs(i[1].offset or 0))
        rest = list(items)
        if not satisfied and oos:
            ex, cr = oos[0]
            ok, detail, fixed = fix_existing_sync(job, ex, cfg, ctl, log, stage, checks)
            if not ok:
                fails.append(f"{lang}: could not re-time ({detail})")
                continue
            satisfied = True
            handled.append(ex.path)
            new_ok.append(fixed)
            msgs.append(f"{ex.path.name.rsplit('.', 2)[-2]} re-timed")
            rest = [i for i in items if i[0] is not ex]
        for ex, cr in rest:
            if cr.status == "bad":
                bad_sigs |= _bad_signatures(ex.path)
            if job.quarantine(ex.path) is not None:
                msgs.append(f"{ex.path.name.rsplit('.', 2)[-2]} removed")
            handled.append(ex.path)
        if not satisfied:
            refetch.append(lang)
    return msgs, fails, handled, refetch, bad_sigs, new_ok


def _better(a, b):
    """cmp for the keep-best rule: -1 if a is the better subtitle.
    1) clearly higher match score  2) clearly smaller timing offset  3) more lines  4) shorter name"""
    if a.ratio is not None and b.ratio is not None and abs(a.ratio - b.ratio) >= 0.02:
        return -1 if a.ratio > b.ratio else 1
    oa, ob = abs(a.offset or 0.0), abs(b.offset or 0.0)
    if abs(oa - ob) >= 0.5:
        return -1 if oa < ob else 1
    if a.n_cues != b.n_cues:
        return -1 if a.n_cues > b.n_cues else 1
    return -1 if a.path.name <= b.path.name else 1


def _keep_best(job, pool, cfg, log):
    """One verified subtitle per language: the best stays, the rest go to removed/."""
    by_lang, msgs, handled = {}, [], []
    for r in pool:
        if not r.path.exists():
            continue
        if not r.n_cues:
            r.n_cues = len(parse_cues(r.path.read_bytes(), r.path.suffix.lower()))
        by_lang.setdefault(r.lang or "?", []).append(r)
    for lang, rs in by_lang.items():
        if len(rs) < 2:
            continue
        rs.sort(key=cmp_to_key(_better))
        keep = rs[0]
        for r in rs[1:]:
            job.quarantine(r.path)
            handled.append(r.path)
            msgs.append(f"{r.path.name.rsplit('.', 2)[-2]} removed (kept {keep.path.name.rsplit('.', 2)[-2]})")
        log(f"  [{lang}] kept {keep.path.name} (match "
            f"{f'{keep.ratio:.2f}' if keep.ratio is not None else '?'}, offset "
            f"{f'{keep.offset:+.2f}s' if keep.offset is not None else '?'}, {keep.n_cues} lines)")
    return msgs, handled


def _fetch_all(job, langs, providers, cfg, ctl, log, stage, rejects, checks, bad_sigs):
    results = []
    for lang in langs:
        ctl.checkpoint()
        results.append(_fetch_language(job, lang, providers, cfg, ctl, log, stage, rejects,
                                       bad_sigs=bad_sigs, checks=checks))
    done = [l for r in results for l in r.done_langs]
    cands = next((r.candidates for r in results if r.candidates), [])
    detail = "; ".join(r.detail for r in results if r.detail)
    if not langs:
        status = ""
    elif len(done) == len(langs):
        note = results[0].note if len(results) == 1 else ", ".join(
            f"{r.done_langs[0]}: {r.note}" for r in results)
        status = f"Done ({note})"
    elif not done and all(r.status == "Not found" for r in results):
        status = "Not found"
    else:
        status = "Failed"
    return status, done, cands, detail, results


# ----------------------------------------------------------------------------- entry points
def _generate_fallback(job, missing, fetch_status, done, cfg, ctl, log, stage, reasons=None):
    """Nothing usable was found online for these languages: transcribe the audio instead.
    reasons = {lang: 'Not found' | other}: 'Not found' (no candidates at all) is governed by
    [transcribe] auto, a language whose candidates all failed or were rejected by auto_failed.
    A language that already has a generated subtitle is left alone. -> (fetch_status, done_langs, note)"""
    have = {e.lang for e in list_external(job.media.path) if e.generated}
    made, errors, done = [], [], list(done)
    reasons = reasons or {}
    for lang in missing:
        if lang in have:
            continue
        nothing = reasons.get(lang, "Not found") == "Not found"
        if not cfg.get("transcribe", "auto" if nothing else "auto_failed", True):
            continue
        if not nothing:
            log(f"  [{lang}] every candidate failed - generating a subtitle from the audio instead")
        ctl.checkpoint()
        try:
            g = generate_subtitle(job, lang, cfg, ctl, log, stage)
        except StopRequested:
            raise
        except Exception as e:  # noqa: BLE001
            log(f"  could not generate a subtitle for [{lang}]: {e}")
            errors.append(f"{lang}: {e}")
            continue
        made.append(f"{g.lang}: {g.note}")      # not added to `done`: a generated subtitle is a fallback
    notes = []
    if made:
        notes.append("Generated by Whisper (" + "; ".join(made) + ")")
    if errors:
        notes.append("Whisper generation failed (" + "; ".join(errors) + ")")
    if not made:
        return fetch_status, done, "; ".join(notes)
    status = ("Generated - no real subtitle found online" if not fetch_status or
              fetch_status.startswith(("Failed", "Not found")) else fetch_status)
    return status, done, "; ".join(notes)


def process_video(media, providers, cfg, ctl, log, stage=lambda s: None, langs=None,
                  probe=None, rejects=None, checks=None, to_check=None, externals=None,
                  known=None, root=None, auto_resolve=None):
    langs = list(cfg.languages() if langs is None else langs)
    auto = cfg.get("external", "auto_resolve", True) if auto_resolve is None else auto_resolve
    job = VideoJob(media, probe, cfg, ctl, log, root)
    check_results, msgs, fails, handled, refetch, bad_sigs = [], [], [], [], [], set()
    try:
        for ex in to_check or []:
            ctl.checkpoint()
            cr = check_existing(job, ex, cfg, ctl, log, stage)
            log(f"  -> existing {ex.path.name}: {cr.status.upper()} {cr.detail}")
            _store(checks, cr)
            check_results.append(cr)
        all_results = list(known or []) + check_results
        new_ok = []
        if auto:
            by_path = {e.path: e for e in (externals or to_check or [])}
            problems = [(by_path[r.path], r) for r in all_results
                        if r.status in ("bad", "out_of_sync") and r.path in by_path]
            if problems:
                ok_langs = {r.lang for r in all_results if r.status == "ok"}
                msgs, fails, handled, refetch, bad_sigs, new_ok = _resolve(
                    job, problems, ok_langs, cfg, ctl, log, stage, checks)
                for f in fails:
                    log(f"  {f}")
            if cfg.get("external", "keep_best_only", True):
                pool = [r for r in all_results if r.status == "ok" and r.path not in set(handled)] + new_ok
                m2, h2 = _keep_best(job, pool, cfg, log)
                msgs += m2
                handled += h2
        fetch_langs = langs + [l for l in refetch if l not in langs]
        fetch_status, done, cands, detail, fetched = _fetch_all(
            job, fetch_langs, providers, cfg, ctl, log, stage, rejects, checks, bad_sigs)
        if cfg.get("transcribe", "auto", True) or cfg.get("transcribe", "auto_failed", True):
            reasons = {l: r.status for l, r in zip(fetch_langs, fetched)}
            fetch_status, done, gen_note = _generate_fallback(
                job, [l for l in fetch_langs if l not in done], fetch_status, done, cfg, ctl, log, stage, reasons)
            if gen_note:
                msgs.append(gen_note)
    finally:
        job.close()
    chk_text = summarize_checks(check_results)
    status = fetch_status or chk_text or "Checked OK"
    if msgs:
        status += " | " + "; ".join(msgs)
    return Result(status, None, detail, cands, done, "; ".join(msgs), check_results, handled,
                  fetch_status, [l for l in refetch if l not in langs])


def process_replace(media, providers, cfg, ctl, log, stage, probe, rejects, checks, problems,
                    ok_langs=(), root=None):
    """Manual 'Resolve marked' (for when auto_resolve is off): the same resolve + fetch logic."""
    job = VideoJob(media, probe, cfg, ctl, log, root)
    try:
        msgs, fails, handled, refetch, bad_sigs, _ = _resolve(job, problems, ok_langs, cfg, ctl,
                                                              log, stage, checks)
        for f in fails:
            log(f"  {f}")
        fetch_status, done, cands, detail, _ = _fetch_all(
            job, refetch, providers, cfg, ctl, log, stage, rejects, checks, bad_sigs)
    finally:
        job.close()
    return Result(fetch_status or ("Resolved: " + "; ".join(msgs)), None, "; ".join(fails),
                  cands, done, "; ".join(msgs), [], handled, fetch_status, list(refetch))


def process_transcribe(media, probe, cfg, ctl, log, stage, lang, root=None):
    """The 'Generate with Whisper' button. Result.status 'Generated (...)'. Never counts as done: a real
    subtitle may still replace it."""
    job = VideoJob(media, probe, cfg, ctl, log, root)
    try:
        g = generate_subtitle(job, lang, cfg, ctl, log, stage)
        return Result(f"Generated ({g.note})", g.path, note=g.note)
    finally:
        job.close()


def process_manual(media, probe, cfg, ctl, log, stage, data, lang, root=None, checks=None, force=False):
    """A subtitle the user chose or imported. Same checks as everything else.
    Result.status: 'Done (...)' saved | 'Rejected' (nothing written; Result.detail = why)
                   | 'Saved unchecked' (force=True after a rejection: original saved as-is)."""
    job = VideoJob(media, probe, cfg, ctl, log, root)
    try:
        content, ext = unpack_subtitle(data, media)
        so, vnote, vstatus, reject, cues = _judge(job, content, ext, lang, cfg, ctl, log, stage)
        out = final_path(media.path, lang, ext)
        if reject and not force:
            log(f"[{media.label}] REJECTED: {reject}")
            return Result("Rejected", detail=reject)
        if out.exists():
            job.quarantine(out)
        if reject:                                   # forced by the user: save the original, unchecked
            out.write_bytes(content)
            log(f"[{media.label}] saved {out.name} WITHOUT passing checks ({reject})")
            return Result("Saved unchecked", out, detail=reject, done_langs=[lang])
        out.write_bytes(so.content)
        retire_generated(media.path, lang, job.root, cfg.get("general", "removed_folder", "removed"), log)
        note = (so.detail if so.rescued else so.note) + (f" ({so.local})" if so.local else "") + vnote
        fully = vstatus == "pass" and (_aligned(so)
                                       or not cfg.get("sync", "enabled", True))
        if checks is not None and fully:
            checks.put(out, "ok", note, so.offset, so.ratio, len(cues))
        log(f"[{media.label}] saved {out.name} ({note})")
        return Result(f"Done ({note})", out, done_langs=[lang], note=note)
    finally:
        job.close()