from pathlib import Path


def short(r):
    """'.en_2.srt' tag of a subtitle file -> 'en_2' (falls back to the language code)."""
    parts = Path(r.path).name.rsplit(".", 2)
    return parts[1] if len(parts) == 3 and parts[1] else (r.lang or "?")


def summarize_checks(results):
    by_lang = {}
    for r in results:
        by_lang.setdefault(r.lang or "?", []).append(r)
    bad_txt, oos_txt, extra, any_ok, unc = [], [], [], False, []
    for lang, rs in by_lang.items():
        oks = [r for r in rs if r.status == "ok"]
        oos = sorted((r for r in rs if r.status == "out_of_sync"), key=lambda r: abs(r.offset or 0))
        bad = [r for r in rs if r.status == "bad"]
        unc += [r for r in rs if r.status == "unchecked"]
        if oks:
            any_ok = True
            extra += oos + bad
        elif oos:
            oos_txt.append(f"{lang} {short(oos[0])} {oos[0].detail}")
            extra += oos[1:] + bad
        elif bad:
            names = ", ".join(short(r) for r in bad)
            bad_txt.append(f"{lang} ({names}): {bad[0].detail}")
    if bad_txt:
        return "Bad subtitle: " + "; ".join(bad_txt)
    if oos_txt:
        return "Out of sync: " + "; ".join(oos_txt)
    if extra:
        return "Extra bad subtitle: " + ", ".join(short(r) for r in extra)
    if unc and not any_ok:
        return "Unchecked: " + unc[0].detail
    return "Checked OK" if any_ok else ""


def is_problem(status):
    return status.startswith(("Bad subtitle", "Out of sync", "Extra bad", "Duplicate"))


def status_kind(s):
    """working | internal | missing | attention | unchecked | ok  (drives colours / filters)"""
    if s.startswith(("Paused", "Pausing", "Stopping", "Stopped")):
        return "working"
    if s.endswith("…"):
        return "working"
    if s.startswith("Internal"):
        return "internal"
    if s.startswith(("Missing", "Not found", "Failed", "Error")):
        return "missing"
    if s.startswith("Generated"):
        return "unchecked"
    if is_problem(s) or "| existing:" in s or "| Ads/links" in s or s.startswith("Duplicate"):
        return "attention"
    if s.startswith("Unchecked"):
        return "unchecked"
    return "ok"
