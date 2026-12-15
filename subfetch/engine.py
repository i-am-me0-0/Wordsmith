"""UI-independent library logic: one Entry per video, scanning, status, running. The Qt layer only
displays this, which also makes it testable without a display."""
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import adscan
from .errors import SubfetchError
from .models import CheckResult, MediaInfo
from .parsing import parse_media
from .pipeline import process_manual, process_replace, process_transcribe, process_video
from .files import quarantine
from .policy import decide
from .probe import ProbeInfo
from .search import search_all
from .status import is_problem, summarize_checks
from .subs import list_external

RETRY = ("Missing", "Not found", "Error", "Failed")


@dataclass
class Entry:
    key: str
    path: Path
    rel: Path
    media: MediaInfo
    probe: ProbeInfo | None = None
    externals: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    to_check: list = field(default_factory=list)
    check_results: list = field(default_factory=list)
    action: str = "ok"                 # decide(): skip_internal | ok | fetch
    reason: str = ""
    status: str = ""
    cands: list | None = None
    ads: dict = field(default_factory=dict)         # subtitle path -> [adscan.Hit]
    ads_internal: list = field(default_factory=list)  # [(track label, [Hit])], report only

    def problems(self):
        return [r for r in self.check_results if r.status in ("bad", "out_of_sync")]


def duplicates(entry, cfg):
    if not cfg.get("external", "keep_best_only", True):
        return []
    langs = {}
    for r in entry.check_results:
        if r.status == "ok":
            langs[r.lang] = langs.get(r.lang, 0) + 1
    return [l for l, n in langs.items() if n > 1]


def entry_status(entry, cfg):
    return with_ads(entry, _base_status(entry, cfg))


def with_ads(entry, status):
    n = sum(len(h) for h in entry.ads.values())
    m = sum(len(h) for _, h in entry.ads_internal)
    if n:
        status += f" | Ads/links: {n} line(s) to review"
    if m:
        status += f" | Ads/links in embedded track: {m} line(s)"
    return status


def _base_status(entry, cfg):
    if entry.action == "skip_internal":
        return entry.reason
    if entry.missing:
        gen = [x for x in entry.externals if x.generated and x.lang in entry.missing]
        return "Generated only (Whisper) - no real subtitle found yet" if gen else "Missing"
    summary = summarize_checks(entry.check_results)
    if is_problem(summary):
        return summary
    dups = duplicates(entry, cfg)
    if dups:
        return "Duplicate subtitles: " + ", ".join(dups)
    if entry.to_check:
        return "Unchecked"
    return "Checked OK" if summary == "Checked OK" else "Has subtitle"


def needs_run(entry, cfg):
    return bool(entry.missing or entry.to_check or duplicates(entry, cfg))


def primary_lang(entry, cfg):
    return (entry.missing or cfg.languages())[0]


def _cached(checks, ex, cfg=None):
    hit = checks.get(ex.path) if checks is not None else None
    if not hit:
        return None
    if cfg is not None and hit.get("status") == "ok" and hit.get("offset") is not None and \
            abs(hit["offset"]) > float(cfg.get("external", "max_offset_ok", 0.25)):
        return None                       # was fine under a looser tolerance: check it again
    return CheckResult(ex.path, ex.lang, hit["status"], hit.get("detail", ""), hit.get("offset"),
                       hit.get("ratio"), hit.get("n_cues", 0) or 0)


def scan_entry(i, path, root, cfg, checks, probe_cache, warn=lambda m: None):
    """Probe + inventory + cached check results for one video."""
    media = parse_media(path)
    pinfo = None
    if str(cfg.get("internal", "policy", "any")).lower() != "never":
        try:
            pinfo = probe_cache.get(path, cfg.get("tools", "ffprobe", "ffprobe"))
        except SubfetchError as e:
            warn(str(e))
    ext = list_external(path)
    dec = decide(pinfo, ext, cfg)
    to_check, cached = [], []
    if cfg.get("external", "check_existing", True):
        for ex in dec.check:
            r = _cached(checks, ex, cfg)
            (cached if r else to_check).append(r or ex)
    try:
        rel = Path(path).relative_to(root)
    except ValueError:
        rel = Path(path.name)
    e = Entry(str(i), path, rel, media, pinfo, ext, list(dec.missing), to_check, cached,
              dec.action, dec.reason)
    e.ads = adscan.scan_externals(ext, cfg)
    e.status = entry_status(e, cfg)
    return e


def refresh_decision(entry, cfg, checks):
    """Recalculate targets and external checks after settings change, using the existing inventory."""
    dec = decide(entry.probe, entry.externals, cfg)
    entry.missing, entry.action, entry.reason = list(dec.missing), dec.action, dec.reason

    known = {r.path: r for r in entry.check_results}
    entry.check_results, entry.to_check = [], []
    if cfg.get("external", "check_existing", True):
        for ex in dec.check:
            r = known.get(ex.path) or _cached(checks, ex, cfg)
            (entry.check_results if r else entry.to_check).append(r or ex)
    entry.status = entry_status(entry, cfg)
    return entry


def refresh_entry(entry, cfg, checks):
    """Re-read the subtitle files on disk; merge with known / cached check results."""
    entry.externals = list_external(entry.media.path)
    known = {r.path: r for r in entry.check_results}
    results, to_check = [], []
    check_on = bool(cfg.get("external", "check_existing", True))
    for ex in entry.externals:
        if ex.forced or ex.generated:
            continue
        r = known.get(ex.path) or _cached(checks, ex, cfg)
        if r is not None:
            results.append(r)
        elif check_on:
            to_check.append(ex)
    entry.check_results, entry.to_check = results, to_check
    entry.ads = adscan.scan_externals(entry.externals, cfg)


def run_entry(entry, mode, providers, cfg, ctl, log, stage, rejects, checks, root):
    """mode 'run' = check + resolve + fetch;  'replace' = manual resolve of marked ones;
    'check' = re-check the subtitle files that are already there (cache ignored), nothing is fetched,
    moved or changed - the result is only shown. -> status."""
    media = entry.media
    if mode == "generate":
        lang = primary_lang(entry, cfg)
        res = process_transcribe(media, entry.probe, cfg, ctl, log, stage, lang, root)
        refresh_entry(entry, cfg, checks)
        entry.status = entry_status(entry, cfg)
        return entry.status
    if mode == "check":
        refresh_entry(entry, cfg, None)
        todo = [x for x in entry.externals if not x.forced and not x.generated]
        if checks is not None:
            for x in todo:
                checks.forget(x.path)
        res = process_video(media, providers, cfg, ctl, log, stage, langs=[], probe=entry.probe,
                            rejects=rejects, checks=checks, to_check=todo, externals=entry.externals,
                            known=[], root=root, auto_resolve=False)
        done = {r.path for r in res.checks}
        entry.check_results = [r for r in entry.check_results if r.path not in done] + res.checks
        entry.cands = entry.cands
        refresh_entry(entry, cfg, checks)
        summary = summarize_checks(entry.check_results)
        _scan_internal(entry, cfg, ctl, log)
        entry.status = with_ads(entry, summary or ("No subtitle file to check" if not todo else "Checked OK"))
        return entry.status
    if mode == "run":
        res = process_video(media, providers, cfg, ctl, log, stage, langs=entry.missing,
                            probe=entry.probe, rejects=rejects, checks=checks,
                            to_check=entry.to_check, externals=entry.externals,
                            known=list(entry.check_results), root=root)
        entry.check_results = [r for r in entry.check_results
                               if r.path not in {c.path for c in res.checks}] + res.checks
    else:
        by_path = {e.path: e for e in entry.externals}
        pairs = [(by_path[r.path], r) for r in entry.problems() if r.path in by_path]
        ok_langs = {r.lang for r in entry.check_results if r.status == "ok"}
        res = process_replace(media, providers, cfg, ctl, log, stage, entry.probe, rejects, checks,
                              pairs, ok_langs, root)
    handled = set(res.handled)
    entry.check_results = [r for r in entry.check_results if r.path not in handled]
    entry.missing = [l for l in dict.fromkeys(entry.missing + res.refetch) if l not in res.done_langs]
    entry.cands = res.candidates or entry.cands
    refresh_entry(entry, cfg, checks)
    summary = summarize_checks(entry.check_results)
    parts = [p for p in (res.fetch_status, ("Resolved: " + res.note) if res.note else "") if p]
    if is_problem(summary) or (summary.startswith("Unchecked") and not parts):
        parts.append(summary)
    _scan_internal(entry, cfg, ctl, log)
    entry.status = with_ads(entry, " | ".join(parts) or summary or "Checked OK")
    return entry.status


def _scan_internal(entry, cfg, ctl, log):
    """Optional (adscan.internal, off by default): look for ads in the video's own subtitle tracks."""
    entry.ads_internal = []
    if not (cfg.get("adscan", "enabled", True) and cfg.get("adscan", "internal", False)):
        return
    try:
        entry.ads_internal = adscan.scan_internal(entry.media.path, entry.probe, cfg, ctl)
    except SubfetchError as e:
        log(f"  (embedded ad scan skipped: {e})")
        return
    for label, hits in entry.ads_internal:
        log(f"  embedded track {label}: {len(hits)} ad/link line(s), e.g. {hits[0].match!r} (report only)")


def remove_ad_lines(entry, path, indices, cfg, checks, root, log=lambda m: None):
    """Remove the chosen ad/link cues from one subtitle file (original -> removed folder).
    -> number of lines removed."""
    old = next((r for r in entry.check_results if r.path == path), None)
    n = adscan.remove_lines(path, indices, root, cfg.get("general", "removed_folder", "removed"), log)
    if old is not None and checks is not None and old.status in ("ok", "bad", "out_of_sync"):
        checks.put(path, old.status, old.detail, old.offset, old.ratio, max(0, (old.n_cues or 0) - n))
    refresh_entry(entry, cfg, checks)
    entry.status = entry_status(entry, cfg)
    return n


def ad_groups(entries):
    """All flagged lines of all videos, grouped by what matched ('www.osdb.link' in 200 files is ONE group).
    -> [{'match': str, 'items': [(entry, subtitle path, Hit)]}], biggest group first."""
    groups = {}
    for e in entries:
        for path, hits in e.ads.items():
            for h in hits:
                g = groups.setdefault(h.match.lower(), {"match": h.match, "items": []})
                g["items"].append((e, path, h))
    return sorted(groups.values(), key=lambda g: (-len(g["items"]), g["match"].lower()))


def ad_total(entries):
    return sum(len(h) for e in entries for h in e.ads.values())


def apply_ad_removal(chosen, cfg, checks, root, log=lambda m: None):
    """chosen = [(entry, path, Hit)]. Each file is re-scanned first and only lines that are still there
    and still match are removed (so a file that changed since the scan is never cut at the wrong place).
    -> (lines removed, files changed)"""
    by_file = {}
    for e, path, h in chosen:
        by_file.setdefault((e.key, path), (e, path, set()))[2].add((h.match.lower(), h.text))
    total = files = 0
    for e, path, keys in by_file.values():
        idx = [h.index for h in adscan.scan_file(path, cfg) if (h.match.lower(), h.text) in keys]
        if idx:
            total += remove_ad_lines(e, path, idx, cfg, checks, root, log)
            files += 1
    return total, files


def ignore_matches(cfg, matches):
    """Add match strings (e.g. 'booking.com') to the ad scan blacklist and save the config."""
    cur = list(cfg.get("adscan", "blacklist", adscan.DEFAULT_BLACKLIST))
    for m in matches:
        if m.lower() not in {x.lower() for x in cur}:
            cur.append(m)
    cfg.set("adscan", "blacklist", cur)
    try:
        cfg.save()
    except Exception:  # noqa: BLE001
        pass


def search_entry(entry, providers, cfg, ctl, log):
    lang = primary_lang(entry, cfg)
    entry.cands = search_all(providers, entry.media, lang, cfg.get("general", "prefer_hi", False), ctl, log)
    return entry.cands


def manual_entry(entry, providers, cfg, ctl, log, stage, cand_or_data, lang, checks, root, force=False):
    """Download (or take imported bytes) -> checks -> save. Returns the Result."""
    if isinstance(cand_or_data, (bytes, bytearray)):
        data = bytes(cand_or_data)
    else:
        prov = next((p for p in providers if p.name == cand_or_data.provider), None)
        if prov is None:
            raise SubfetchError("provider not available")
        stage("Downloading…")
        data = prov.download(cand_or_data, entry.media)
    res = process_manual(entry.media, entry.probe, cfg, ctl, log, stage, data, lang, root, checks, force)
    res.raw = data
    if res.done_langs:
        entry.missing = [l for l in entry.missing if l not in res.done_langs]
        refresh_entry(entry, cfg, checks)
        entry.status = entry_status(entry, cfg) if res.status.startswith("Saved") else \
            (summarize_checks(entry.check_results) or res.status)
    return res


def remove_external(entry, ex, cfg, checks, root):
    """Move one subtitle file to the removed folder (never deletes) and bring the entry up to date.
    -> the new path, or None if the file was already gone."""
    dest = quarantine(ex.path, root, cfg.get("general", "removed_folder", "removed"))
    if checks is not None:
        checks.forget(ex.path)
    entry.check_results = [r for r in entry.check_results if r.path != ex.path]
    refresh_entry(entry, cfg, checks)
    dec = decide(entry.probe, entry.externals, cfg)
    entry.missing, entry.action, entry.reason = list(dec.missing), dec.action, dec.reason
    entry.status = entry_status(entry, cfg)
    return dest


def transcribe_entry(entry, cfg, ctl, log, stage, lang, checks, root):
    """'Generate with Whisper' for one video. Returns the Result; the entry is refreshed from disk."""
    res = process_transcribe(entry.media, entry.probe, cfg, ctl, log, stage, lang, root)
    refresh_entry(entry, cfg, checks)          # a generated subtitle never counts as the real thing,
    entry.status = entry_status(entry, cfg)    # so entry.missing is left as it was ('Generated only ...')
    return res


_QUAL = re.compile(r"\(?\b(?:\d{3,4}p|web[-. ]?(?:hd|dl|rip)?|hdtv|blu-?ray|bdrip|dvdrip|x26[45]|h\.?26[45]|"
                   r"hevc|avc|aac|esub|dimension|remux)\b\)?", re.I)


def display_name(entry):
    m = entry.media
    if m.kind == "episode" and m.season is not None and m.episode is not None:
        title = re.sub(r"[()\[\]]", " ", _QUAL.sub(" ", m.release))
        title = re.sub(r"\s+", " ", title).strip(" -")
        return f"S{m.season:02d}E{m.episode:02d}   {title}".rstrip()
    return f"{m.title} ({m.year})" if m.year else (m.title or entry.path.stem)