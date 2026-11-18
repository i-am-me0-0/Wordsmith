from .errors import ProviderDisabled, ProviderError
from .ranking import score_candidate


def search_all(providers, media, language, prefer_hi, ctl, log):
    """Query every enabled provider, merge, rank. A failing provider never blocks the rest."""
    cands, seen = [], set()
    for p in providers:
        if not p.enabled:
            continue
        ctl.checkpoint()
        try:
            found = p.search(media, language)
            log(f"  {p.name}: {len(found)} result(s)")
        except ProviderDisabled as e:
            p.disable(str(e))
            log(f"  {p.name}: DISABLED for this run - {e}")
            continue
        except ProviderError as e:
            log(f"  {p.name}: error - {e}")
            continue
        except Exception as e:  # noqa: BLE001  (third-party code: never let it kill the run)
            log(f"  {p.name}: unexpected error - {type(e).__name__}: {e}")
            continue
        for c in found:
            key = (c.provider, c.url)
            if key not in seen:
                seen.add(key)
                cands.append(c)
    for c in cands:
        score_candidate(media, c, prefer_hi)
    cands.sort(key=lambda c: c.score, reverse=True)      # stable: provider order breaks ties
    return [c for c in cands if c.score > -500]
