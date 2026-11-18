"""Language code helpers. Everything internal is a lowercase 2-letter code ('en')."""

# alpha2 -> aliases (ISO 639-2 B/T codes, common names). mkv tags use 3-letter codes.
LANGS = {
    "en": ("eng", "english"), "nl": ("nld", "dut", "dutch", "nederlands"),
    "fr": ("fra", "fre", "french", "francais"), "de": ("deu", "ger", "german", "deutsch"),
    "es": ("spa", "spanish", "espanol"), "it": ("ita", "italian"),
    "pt": ("por", "portuguese"), "ja": ("jpn", "japanese"), "ko": ("kor", "korean"),
    "zh": ("zho", "chi", "chinese", "chs", "cht"), "ru": ("rus", "russian"),
    "ar": ("ara", "arabic"), "tr": ("tur", "turkish"), "pl": ("pol", "polish"),
    "sv": ("swe", "swedish"), "da": ("dan", "danish"), "no": ("nor", "nob", "nno", "norwegian"),
    "fi": ("fin", "finnish"), "cs": ("ces", "cze", "czech"), "el": ("ell", "gre", "greek"),
    "he": ("heb", "hebrew"), "hu": ("hun", "hungarian"), "ro": ("ron", "rum", "romanian"),
    "id": ("ind", "indonesian"), "th": ("tha", "thai"), "vi": ("vie", "vietnamese"),
    "uk": ("ukr", "ukrainian"), "hi": ("hin", "hindi"), "bg": ("bul", "bulgarian"),
    "hr": ("hrv", "croatian"), "sr": ("srp", "serbian"), "sk": ("slk", "slo", "slovak"),
    "sl": ("slv", "slovenian"), "ca": ("cat", "catalan"), "ms": ("msa", "may", "malay"),
}

_ALIAS = {}
for _a2, _names in LANGS.items():
    _ALIAS[_a2] = _a2
    for _n in _names:
        _ALIAS[_n] = _a2

UNKNOWN = {"", "und", "unk", "zxx", "mul", "mis", "qaa"}


def normalize(code):
    """'eng' / 'EN' / 'Dutch' -> 'en' / 'en' / 'nl'.  Unknown or 'und' -> None."""
    if not code:
        return None
    c = str(code).strip().lower().replace("_", "-").split("-")[0]
    if c in UNKNOWN:
        return None
    return _ALIAS.get(c)
