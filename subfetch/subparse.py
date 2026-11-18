"""Minimal subtitle parsing (srt / vtt / ass / ssa) for sanity checks and, later, verification."""
import re
from dataclasses import dataclass


@dataclass
class Cue:
    start: float
    end: float
    text: str


def decode_bytes(b):
    if b.startswith(b"\xef\xbb\xbf"):
        return b[3:].decode("utf-8", "replace")
    if b.startswith((b"\xff\xfe", b"\xfe\xff")):
        return b.decode("utf-16", "replace")
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        import cchardet              # installed with ffsubsync (faust-cchardet)
        enc = (cchardet.detect(b) or {}).get("encoding")
        if enc:
            return b.decode(enc, "replace")
    except Exception:
        pass
    return b.decode("cp1252", "replace")


_TS = r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})"
_TIMING = re.compile(_TS + r"\s*-->\s*" + _TS)
_TAGS = re.compile(r"<[^>]+>|\{[^}]*\}")


def _secs(h, m, s, ms):
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000


def clean_text(t):
    return re.sub(r"\s+", " ", _TAGS.sub("", t)).strip()


def _parse_srt(text):
    cues, cur = [], None
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        m = _TIMING.search(line)
        if m:
            g = m.groups()
            cur = Cue(_secs(*g[:4]), _secs(*g[4:]), "")
            cues.append(cur)
        elif cur is not None:
            if line.strip() == "":
                cur = None
            else:
                cur.text += " " + line
    for c in cues:
        c.text = clean_text(c.text)
    return cues


def _ass_time(s):
    h, m, rest = s.strip().split(":")
    sec = float(rest)
    return int(h) * 3600 + int(m) * 60 + sec


def _parse_ass(text):
    cues = []
    for line in text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line[9:].split(",", 9)
        if len(parts) < 10:
            continue
        try:
            start, end = _ass_time(parts[1]), _ass_time(parts[2])
        except ValueError:
            continue
        cues.append(Cue(start, end, clean_text(parts[9].replace("\\N", " ").replace("\\n", " "))))
    return cues


def parse_cues(content, ext):
    if isinstance(content, bytes):
        content = decode_bytes(content)
    ext = ext.lower()
    if ext in (".srt", ".vtt"):
        return _parse_srt(content)
    if ext in (".ass", ".ssa"):
        return _parse_ass(content)
    return []


def check_sanity(cues, duration, cfg):
    """None if plausible, else a short reason it should be rejected."""
    min_cues = int(cfg.get("checks", "min_cues", 20))
    lo = float(cfg.get("checks", "min_span_ratio", 0.35))
    hi = float(cfg.get("checks", "max_span_ratio", 1.12))
    if len(cues) < min_cues:
        return f"only {len(cues)} cues parsed"
    last = max(c.end for c in cues)
    if duration:
        r = last / duration
        if r > hi:
            return f"runs to {last / 60:.0f} min but the video is {duration / 60:.0f} min (wrong cut?)"
        if r < lo:
            return f"ends at {last / 60:.0f} min of a {duration / 60:.0f} min video (incomplete?)"
    return None


def cue_signature(cues):
    """Fingerprint of a subtitle's timing + text, independent of encoding and line endings."""
    import hashlib
    if not cues:
        return None
    h = hashlib.sha1()
    for c in cues[:80]:
        h.update(f"{round(c.start, 1)}|{re.sub(r'[^a-z0-9]+', '', c.text.lower())}\n".encode())
    return h.hexdigest()


def _fmt_clock(t, sep):
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _fmt_ass(t):
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def fix_overlaps(pairs, min_dur=0.4, gap=0.04):
    """[(start, end)] in file order -> same, with no overlaps / reordering. A time map with a downward
    step (a cut) can push the next cue in front of the previous one: trim the earlier cue, or if that
    would leave it too short, push the later one back."""
    out = [list(p) for p in pairs]
    for i in range(1, len(out)):
        prev, cur = out[i - 1], out[i]
        if cur[0] < prev[1] - 0.001:
            if cur[0] - prev[0] >= min_dur:
                prev[1] = cur[0] - gap
            else:
                cur[0] = prev[1] + gap
                cur[1] = max(cur[1], cur[0] + min_dur)
        if cur[1] <= cur[0]:
            cur[1] = cur[0] + min_dur
    return [tuple(p) for p in out]


def retime_map(content, ext, fn):
    """Apply new_time = fn(time) to every cue (srt/vtt/ass/ssa). Text and styling are untouched.
    srt/vtt: cues that a non-linear map would overlap or reorder are trimmed. Returns UTF-8 bytes."""
    text = decode_bytes(content) if isinstance(content, (bytes, bytearray)) else content
    ext = ext.lower()
    if ext in (".srt", ".vtt"):
        sep = "," if ext == ".srt" else "."
        ms = list(_TIMING.finditer(text))
        new = fix_overlaps([(fn(_secs(*m.groups()[:4])), fn(_secs(*m.groups()[4:]))) for m in ms])
        out, pos = [], 0
        for m, (a, b) in zip(ms, new):
            out.append(text[pos:m.start()])
            out.append(f"{_fmt_clock(a, sep)} --> {_fmt_clock(b, sep)}")
            pos = m.end()
        out.append(text[pos:])
        return "".join(out).encode("utf-8")
    if ext in (".ass", ".ssa"):
        out = []
        for line in text.splitlines():
            if line.startswith("Dialogue:"):
                parts = line.split(",", 3)
                if len(parts) == 4:
                    try:
                        parts[1] = _fmt_ass(fn(_ass_time(parts[1])))
                        parts[2] = _fmt_ass(fn(_ass_time(parts[2])))
                        line = ",".join(parts)
                    except ValueError:
                        pass
            out.append(line)
        return "\n".join(out).encode("utf-8")
    return text.encode("utf-8")


def retime(content, ext, a, b):
    """Apply new_time = a * time + b to every cue."""
    return retime_map(content, ext, lambda t: a * t + b)


def write_srt(cues):
    """[(start, end, text)] -> SRT bytes (UTF-8, no BOM)."""
    out = []
    for i, (a, b, text) in enumerate(cues, 1):
        out.append(f"{i}\n{_fmt_clock(a, ',')} --> {_fmt_clock(b, ',')}\n{text}\n")
    return ("\n".join(out)).encode("utf-8")


def retime_cues(content, ext, fn):
    """Re-time cue by cue: fn(index, start, end) -> (new_start, new_end), or None to drop the cue.
    The index counts cues in file order (the same order parse_cues returns). Text and styling stay;
    SRT numbering is rewritten after drops. Returns UTF-8 bytes."""
    text = decode_bytes(content) if isinstance(content, (bytes, bytearray)) else content
    ext = ext.lower()
    if ext in (".srt", ".vtt"):
        sep = "," if ext == ".srt" else "."
        blocks = re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n").replace("\r", "\n").strip("\n"))
        out, idx, n = [], 0, 0
        for blk in blocks:
            m = _TIMING.search(blk)
            if not m:
                out.append(blk)                      # header / note block
                continue
            g = m.groups()
            new = fn(idx, _secs(*g[:4]), _secs(*g[4:]))
            idx += 1
            if new is None:
                continue
            n += 1
            head = blk[:m.start()]
            lines = head.split("\n")
            if ext == ".srt" and len(lines) >= 1 and lines[0].strip().isdigit():
                lines[0] = str(n)
                head = "\n".join(lines)
            tail = blk[m.end():]
            out.append(f"{head}{_fmt_clock(new[0], sep)} --> {_fmt_clock(new[1], sep)}{tail}")
        return ("\n\n".join(out) + "\n").encode("utf-8")
    if ext in (".ass", ".ssa"):
        out, idx = [], 0
        for line in text.splitlines():
            if line.startswith("Dialogue:"):
                parts = line.split(",", 3)
                try:
                    a, b = _ass_time(parts[1]), _ass_time(parts[2])
                except (ValueError, IndexError):
                    out.append(line)
                    continue
                new = fn(idx, a, b)
                idx += 1
                if new is None:
                    continue
                parts[1], parts[2] = _fmt_ass(new[0]), _fmt_ass(new[1])
                line = ",".join(parts)
            out.append(line)
        return "\n".join(out).encode("utf-8")
    return text.encode("utf-8")

