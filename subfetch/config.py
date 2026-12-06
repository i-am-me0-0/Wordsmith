"""TOML config (read with tomllib, written by a tiny serializer).

Secrets can also come from environment variables, which win over the file and
are never written back to it:
    SUBDL_API_KEY, OPENSUBTITLES_USERNAME, OPENSUBTITLES_PASSWORD, OPENSUBTITLES_API_KEY
"""
import copy
import json
import os
import tomllib
from pathlib import Path

CONFIG_PATH = Path(os.environ.get("SUBFETCH_CONFIG") or Path.home() / ".subfetch" / "config.toml")
LEGACY_JSON = Path.home() / ".subdl_fetcher.json"

DEFAULTS = {
    "general": {
        "folder": "",                 # the folder currently in use (also what the app opens with)
        "folders": [],                # up to two folders remembered in Settings, switchable from the header
        "languages": ["en"],          # 2-letter codes; only these are fetched
        "recursive": True,
        "prefer_hi": False,
        "show_all": False,
        "max_candidates_per_video": 8,
        "remember_rejected": True,
        "removed_folder": "removed",   # bad / replaced subtitles are MOVED to <scanned folder>/removed/...
        "request_delay": 0.6,
        "config_version": 5,           # bumped when saved defaults must be migrated (see _migrate)
    },
    "internal": {
        "policy": "any",          # any: skip if the mkv has ANY subtitle track | target: skip only if it
                                  # has one in a wanted language | never: ignore internal tracks
        "ignore_forced": True,    # forced-only tracks (signs/songs) don't count as 'has subtitles'
    },
    "external": {
        "untagged": "target",     # 'Movie.srt' without a language tag: count as target language | ignore
        "check_existing": True,
        "trust_generated": True,  # treat Whisper-generated subtitles as good enough to satisfy a language
        "keep_best_only": True,   # keep ONE verified subtitle per language per video (best match, then most lines)
        "auto_resolve": True,     # one pass: re-time out-of-sync, move bad ones to removed/, fetch replacements   # test loose subtitles (sanity + sync + verify); mark the bad ones
        "max_offset_ok": 0.25,    # seconds; a correct subtitle shifted more than this gets re-timed (original -> removed/)
    },
    "tools": {"ffprobe": "ffprobe", "ffmpeg": "ffmpeg"},
    "sync": {
        "enabled": True,
        "command": "",            # empty = auto-detect ffsubsync; or a path to ffs.exe in another venv
        "timeout_seconds": 900,
        "max_offset_seconds": 60, # how far ffsubsync may shift the subtitle
        "reject_offset_over": 45, # a candidate needing a bigger shift is rejected (different cut)
        "reject_ratio": 0.0,      # match score below this = reject outright (negative = anti-correlated)
        "weak_ratio": 0.10,       # below this the text/timing verification MUST pass (the score varies
                                  # a lot per episode, 0.03-0.31 on good subtitles, so it can't decide alone)
        "fix_framerate": True,
        "deep_check": False,      # compare every line with a Whisper transcript, even after a good plain sync (slow)
        "deep_tolerance": 0.5,    # ... and re-time line by line if lines are further off than this (s)
        "local_resync": True,     # also check the subtitle part by part and re-time parts that differ
        "local_trigger": 0.40,    # ... when at least two parts are off by this many seconds
        "local_windows": 12,
        "local_half_window": 120,
        "local_search": 2.0,
        "local_min_z": 3.0,
        "local_min_gain": 0.01,
    },
    "anchors": {                  # rescue: re-time a subtitle line by line from the Whisper transcript
        "enabled": True,
        "min_coverage": 0.30,     # share of the subtitle's words that must be heard, in order
        "lead": 0.15,             # show lines this long before the word onset
        "on_text_mismatch": True, # also try it when a synced subtitle fails the text check
    },
    "adscan": {                   # advertising / watermark lines (URLs, site names) in subtitles
        "enabled": True,          # find them in the subtitle files next to videos (cheap, read-only)
        "internal": False,        # also look inside the video's own subtitle tracks (slower, report only)
        "blacklist": ["wgbh.org", "ncicap.org"],   # matches that are never flagged
    },
    "checks": {"min_cues": 20, "min_span_ratio": 0.6, "max_span_ratio": 1.12},
    "verify": {
        "enabled": True,
        "text_match_languages": ["en"],   # text check only if subtitle language == audio language
                                          # AND listed here; everything else gets the timing check
        "whisper_model": "small",
        "device": "auto",                 # auto | cuda | cpu   (auto falls back to CPU on CUDA errors)
        "compute_type": "int8_float16",
        "checkpoints": [0.25, 0.55, 0.85],   # the middle one catches cuts / piecewise offsets
        "attempts": 3,                    # dialogue lines tried per checkpoint
        "min_ratio": 0.6,                 # fuzzy text match needed (whisper is imperfect)
        "min_words": 6,
        "clip_pad_seconds": 1.5,
        "timing_positions": [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95],
        "timing_min_z": 2.5,              # PROVISIONAL: median z over all windows (good sub +5, wrong +0.8)
        "timing_min_share": 0.5,          # PROVISIONAL: share of windows with z >= 2
        "vad_aggressiveness": 2,
    },
    "providers": {"enabled": ["subdl", "subliminal"],
                  "auto_free": True},     # also use free sources that need no account or key (osorg)
    "subdl": {"api_key": ""},
    "opensubtitles": {"username": "", "password": "", "api_key": ""},
    "subliminal": {"providers": ["podnapisi", "gestdown", "tvsubtitles"],
                   "extra": ["bsplayer"]},   # keyless extras, added to the list above (unknown names are skipped)
    "transcribe": {                          # generate a subtitle from the audio with Whisper
        "whisper_model": "medium",           # small = fast, medium = good, large-v3 = best (slow on a 1660 Ti)
        "auto": True,                        # on a Run: nothing found online ("Not found") -> generate one
        "auto_failed": True,                 # ... and when candidates were found but every one failed / was rejected
        "beam_size": 5,
        "max_line_chars": 42,
        "head_pass": True,                   # re-listen to the opening without the speech detector (a lost first sentence)
        "head_seconds": 150,
        "lead_in": 0.25,                     # show each line this much before Whisper's word onset
        "unload_after": False,               # reuse Whisper between videos; unload on pause, stop, or run completion
    },
}

ENV = {
    ("subdl", "api_key"): "SUBDL_API_KEY",
    ("opensubtitles", "username"): "OPENSUBTITLES_USERNAME",
    ("opensubtitles", "password"): "OPENSUBTITLES_PASSWORD",
    ("opensubtitles", "api_key"): "OPENSUBTITLES_API_KEY",
}

HEADER = (
    "# subfetch config\n"
    "# WARNING: passwords and API keys here are stored in plain text.\n"
    "# Fine for a personal machine; don't share this file.\n\n"
)


VERSION = 6


def _migrate(data, parsed):
    """The config file stores every value, so a changed default never reaches an existing install. Values
    that are still exactly the OLD default are moved to the new one; anything the user changed is kept."""
    ver = int((parsed.get("general") or {}).get("config_version", 1) or 1)
    notes = []
    if ver < 2:
        ext = data.get("external", {})
        if ext.get("max_offset_ok") == 1.5:
            ext["max_offset_ok"] = 0.25
            notes.append("external.max_offset_ok 1.5 -> 0.25")
        ver_ = data.get("verify", {})
        if list(ver_.get("checkpoints", [])) == [0.25, 0.85]:
            ver_["checkpoints"] = [0.25, 0.55, 0.85]
            notes.append("verify.checkpoints now include 55%")
        anc = data.get("anchors", {})
        if anc.get("min_ratio") == 0.75:
            anc["min_ratio"] = 0.70
    if ver < 3:
        tr = data.setdefault("transcribe", {})
        if tr.get("auto") is False:                    # the old default was off; Whisper is now the safety net
            tr["auto"] = True
            notes.append("transcribe.auto off -> on (generate when nothing is found online)")
    if ver < 4:
        ext = data.setdefault("external", {})
        if ext.get("trust_generated") is False:
            ext["trust_generated"] = True
            notes.append("external.trust_generated off -> on (reuse generated subtitles)")
    if ver < 5:
        tr = data.setdefault("transcribe", {})
        if tr.get("unload_after") is True:
            tr["unload_after"] = False
            notes.append("transcribe.unload_after on -> off (reuse Whisper between videos)")
    if ver < 6:
        gen = data.setdefault("general", {})
        cur = str(gen.get("folder", "")).strip()
        remembered = [str(x).strip() for x in (gen.get("folders") or []) if str(x).strip()]
        remembered = list(dict.fromkeys(remembered))[:2]
        if not remembered and cur:                    # nothing saved yet: the folder in use becomes the first one
            remembered = [cur]
        gen["folders"] = remembered
        if remembered:
            notes.append("general.folders now remembers up to two folders (switch from the header)")
    data.setdefault("general", {})["config_version"] = VERSION
    return notes


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def _fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return json.dumps(str(v))          # JSON string escapes are valid TOML basic strings


def dumps(data):
    out = []
    for section, values in data.items():
        out.append(f"[{section}]")
        for k, v in values.items():
            out.append(f"{k} = {_fmt(v)}")
        out.append("")
    return "\n".join(out)


class Config:
    def __init__(self, data, path=CONFIG_PATH):
        self.data = data            # file values (what gets saved)
        self.path = Path(path)
        self.migrated = None        # notes about values moved to new defaults on load (set by load())

    @classmethod
    def load(cls, path=CONFIG_PATH):
        path = Path(path)
        data = copy.deepcopy(DEFAULTS)
        migrated, old_version = None, VERSION
        if path.is_file():
            try:
                parsed = tomllib.loads(path.read_text(encoding="utf-8"))
                g = parsed.get("general", {})
                if "languages" not in g and "language" in g:      # older config format
                    g["languages"] = [g["language"]]
                g.pop("language", None)
                _merge(data, parsed)
                old_version = int((parsed.get("general") or {}).get("config_version", 1) or 1)
                migrated = _migrate(data, parsed)
            except (OSError, tomllib.TOMLDecodeError):
                migrated = None
        elif LEGACY_JSON.is_file():          # one-time import of the old tkinter app's settings
            try:
                old = json.loads(LEGACY_JSON.read_text(encoding="utf-8"))
                data["subdl"]["api_key"] = old.get("api_key", "")
                for k in ("folder", "language", "prefer_hi", "recursive", "show_all"):
                    if k in old:
                        data["general"][k] = old[k]
                legacy = data["general"].pop("language", None)
                if isinstance(legacy, str):
                    data["general"]["languages"] = [legacy.lower()]
                first = str(data["general"].get("folder", "")).strip()
                if first:
                    data["general"]["folders"] = [first]   # the switcher's first slot
            except Exception:
                pass
        cfg = cls(data, path)
        cfg.migrated = migrated
        if not path.is_file() or (migrated is not None and old_version < VERSION):
            cfg.save()
        return cfg

    def get(self, section, key, default=None):
        env = ENV.get((section, key))
        if env and os.environ.get(env):
            return os.environ[env]
        return self.data.get(section, {}).get(key, default)

    def languages(self):
        """Target languages as a de-duplicated list of 2-letter codes (default ['en'])."""
        from .langs import normalize
        raw = self.get("general", "languages", ["en"])
        if isinstance(raw, str):
            raw = raw.replace(";", ",").split(",")
        out = []
        for item in raw:
            code = normalize(item)
            if code and code not in out:
                out.append(code)
        return out or ["en"]

    def set(self, section, key, value):
        self.data.setdefault(section, {})[key] = value

    def folders(self):
        """The folders remembered for the header switcher: trimmed, de-duplicated, at most two."""
        raw = self.get("general", "folders", [])
        if isinstance(raw, str):
            raw = [raw]
        out = []
        for item in raw:
            p = str(item or "").strip()
            if p and p not in out:
                out.append(p)
        return out[:2]

    def save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(HEADER + dumps(self.data), encoding="utf-8")
        except OSError:
            pass