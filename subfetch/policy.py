"""Decide what to do with one video, given its internal tracks and external files."""
from dataclasses import dataclass, field


@dataclass
class Decision:
    action: str                    # "skip_internal" | "ok" | "fetch"
    missing: list = field(default_factory=list)     # target languages still needed
    reason: str = ""
    check: list = field(default_factory=list)       # existing external subs to QA (phase 3/4)


def describe_tracks(tracks):
    return ", ".join(f"{t.codec}/{t.lang or 'und'}" for t in tracks)


def decide(probe, externals, cfg):
    langs = cfg.languages()
    policy = str(cfg.get("internal", "policy", "any")).lower()          # any | target | never
    ignore_forced = bool(cfg.get("internal", "ignore_forced", True))
    untagged = str(cfg.get("external", "untagged", "target")).lower()   # target | ignore

    tracks = []
    if probe is not None and policy != "never":
        tracks = [t for t in probe.subs if not (ignore_forced and t.forced)]

    # Default behaviour: any internal subtitle track -> leave the file completely alone.
    if policy == "any" and tracks:
        return Decision("skip_internal", [], f"Internal: {describe_tracks(tracks)}")

    covered = set()
    if policy == "target":
        for t in tracks:
            if t.lang in langs:
                covered.add(t.lang)
            elif t.lang is None and untagged == "target":
                covered.add(langs[0])

    generated = [e for e in externals if e.generated]
    externals = [e for e in externals if not (ignore_forced and e.forced) and not e.generated]
    for e in externals:
        if e.lang:
            covered.add(e.lang)
        elif untagged == "target":
            covered.add(langs[0])
    if cfg.get("external", "trust_generated", False):
        covered.update(e.lang for e in generated if e.lang)

    missing = [l for l in langs if l not in covered]
    if policy == "target" and tracks and not missing:
        return Decision("skip_internal", [], f"Internal: {describe_tracks(tracks)}")
    if not missing:
        return Decision("ok", [], "Has subtitle", check=externals)
    return Decision("fetch", missing, "Missing", check=externals)
