"""Find advertising / watermark lines in subtitles (site names, URLs, 'Downloaded from ...') so they can
be reviewed and removed. Detection is cheap (regular expressions over the cue text) and read-only;
removal is a separate, explicit action that keeps the original in the removed folder.

A line is flagged when it contains a web address or a site name (see PATTERNS). Anything in the
blacklist (config: adscan.blacklist) is never flagged: captioning credits, sites that are named in
real dialogue, ...
"""
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import SubfetchError
from .files import quarantine
from .subparse import parse_cues, retime_cues

SCAN_EXTS = {".srt", ".ass", ".ssa", ".vtt"}

_TLDS = (
    "com|org|net|info|biz|pro|io|app|dev|ai|cloud|digital|to|tv|cc|gg|co|me|ink|bz|plus|"
    "xyz|site|online|store|club|media|video|stream|download|watch|film|show|link|click|top|lol|wtf|tech|"
    "tk|ml|ga|cf|gq|pw|us|uk|eu|de|fr|ca|au|ru|nl|be|pl|cz|sk|hu|se|no|dk|fi|pt|es|it|"
    "gr|tr|ro|hr|si|at|ch|mx|ar|br|in|id|sg|ph|vn|th|nz|za|jp|cn|kr|mobi"
)

_PATTERNS = [
    (r"\bpahe\.ink\b", "pahe.ink", re.I),
    (r"\bpahe\.in\b", "pahe.in", re.I),
    (r"\bYTS\.(?:BZ|MX|AG|AM|LT)\b", "YTS site", re.I),
    (r"https?://", "URL (http/https)", re.I),
    (r"\bYTS\b", "YTS (brand name)", re.I),
    (r"\bwww\.[\w\-]+\.[a-z]{2,}", "web address (www.)", re.I),
    # the top-level domain must be lowercase: this keeps 'sugar.No' (a sentence joined by a typo) out;
    # (?<!@) skips e-mail addresses
    (rf"(?<!@)\b[\w\-]+\.(?:{_TLDS})\b(?!\.)", "domain (.com/.org/...)", 0),
]
COMPILED = [(re.compile(p, f), label) for p, label, f in _PATTERNS]

DEFAULT_BLACKLIST = ["wgbh.org", "ncicap.org"]


@dataclass
class Hit:
    index: int          # cue number in file order (what retime_cues counts)
    start: float
    end: float
    text: str
    match: str
    label: str


def _blacklist(cfg):
    items = cfg.get("adscan", "blacklist", DEFAULT_BLACKLIST) if cfg is not None else DEFAULT_BLACKLIST
    if isinstance(items, str):
        items = [x for x in re.split(r"[,;\n]", items)]
    return {str(x).strip().lower() for x in items if str(x).strip()}


def scan_cues(cues, blacklist=()):
    """-> [Hit]. One hit per cue (the first pattern that matches)."""
    skip = {b.lower() for b in blacklist}
    hits = []
    for i, c in enumerate(cues):
        text = re.sub(r"\{[^}]*\}", "", c.text).replace("\n", " ").strip()
        for pat, label in COMPILED:
            m = pat.search(text)
            if m:
                if m.group(0).lower() in skip:
                    break
                hits.append(Hit(i, c.start, c.end, text, m.group(0), label))
                break
    return hits


def scan_content(content, ext, cfg=None):
    if ext.lower() not in SCAN_EXTS:
        return []
    return scan_cues(parse_cues(content, ext), _blacklist(cfg))


def scan_file(path, cfg=None):
    path = Path(path)
    if path.suffix.lower() not in SCAN_EXTS:
        return []
    try:
        return scan_content(path.read_bytes(), path.suffix, cfg)
    except OSError:
        return []


def scan_externals(externals, cfg):
    """{path: [Hit]} for the subtitle files next to a video (Whisper-generated ones cannot contain ads)."""
    if cfg is not None and not cfg.get("adscan", "enabled", True):
        return {}
    out = {}
    for ex in externals:
        if ex.generated:
            continue
        hits = scan_file(ex.path, cfg)
        if hits:
            out[ex.path] = hits
    return out


def scan_internal(media_path, probe, cfg, ctl=None):
    """Embedded text tracks, extracted with ffmpeg. Report only: a track inside a video cannot be edited
    here. -> [(track label, [Hit])]"""
    import shutil
    import subprocess
    out = []
    if probe is None:
        return out
    name = cfg.get("tools", "ffmpeg", "ffmpeg")
    exe = shutil.which(name) or (name if Path(name).is_file() else None)
    if not exe:
        raise SubfetchError("ffmpeg not found")
    for t in probe.subs:
        if t.codec.lower() not in ("subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"):
            continue
        if ctl is not None:
            ctl.checkpoint()
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            p = subprocess.run([exe, "-nostdin", "-v", "error", "-i", str(media_path), "-map", f"0:{t.index}",
                                "-f", "srt", "pipe:1"], capture_output=True, timeout=180,
                               creationflags=flags)
        except (subprocess.TimeoutExpired, OSError):
            continue
        hits = scan_content(p.stdout, ".srt", cfg) if p.stdout else []
        if hits:
            out.append((f"{t.lang or 'und'}{' ' + t.title if t.title else ''} (stream {t.index})", hits))
    return out


def remove_lines(path, indices, root, folder, log=lambda m: None):
    """Write the subtitle without the cues `indices`. The original goes to the removed folder first
    (nothing is deleted). -> number of cues removed."""
    path = Path(path)
    drop = set(indices)
    content = path.read_bytes()
    n_before = len(parse_cues(content, path.suffix))
    new = retime_cues(content, path.suffix, lambda i, s, e: None if i in drop else (s, e))
    n_after = len(parse_cues(new, path.suffix))
    if n_before - n_after != len(drop & set(range(n_before))):
        raise SubfetchError("the edited subtitle does not have the expected number of lines - not written")
    dest = quarantine(path, root, folder)
    if dest is not None:
        log(f"  moved {path.name} -> {dest.parent.name}/{dest.name}")
    path.write_bytes(new)
    log(f"  removed {n_before - n_after} ad/link line(s) from {path.name}")
    return n_before - n_after
