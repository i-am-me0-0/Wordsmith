from .subdl import SubdlProvider
from .opensubtitles_org import OpenSubtitlesOrgProvider
from .subliminal_ import SubliminalProvider

REGISTRY = {"subdl": SubdlProvider, "subliminal": SubliminalProvider, "osorg": OpenSubtitlesOrgProvider}
FREE_NO_ACCOUNT = ("osorg",)      # added automatically (setting [providers] auto_free)


def build_providers(cfg, log=print):
    out = []
    names = list(cfg.get("providers", "enabled", []))
    if cfg.get("providers", "auto_free", True):
        names += [n for n in FREE_NO_ACCOUNT if n not in names]
    for name in names:
        cls = REGISTRY.get(name)
        if cls is None:
            log(f"Unknown provider '{name}' in config - ignored.")
            continue
        out.append(cls(cfg))
    return out
