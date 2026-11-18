"""Adapter around subliminal (Podnapisi, Gestdown, TVsubtitles, OpenSubtitles.com ...).

NOTE: written against subliminal 2.x from memory and not run against the live
services yet - use the 'Test providers' button first and paste me the log if
anything misbehaves. All subliminal calls are isolated in this one file.
"""
from ..errors import ProviderDisabled, ProviderError
from ..files import opensubtitles_hash
from ..models import Candidate
from .base import Provider


class SubliminalProvider(Provider):
    name = "subliminal"
    trust = 3

    def __init__(self, cfg):
        super().__init__(cfg)
        self.names = list(cfg.get("subliminal", "providers") or [])
        for extra in cfg.get("subliminal", "extra", []) or []:        # keyless extras (config default)
            if extra not in self.names:
                self.names.append(extra)
        self.os_user = (cfg.get("opensubtitles", "username") or "").strip()
        self.os_pass = (cfg.get("opensubtitles", "password") or "").strip()
        self.os_key = (cfg.get("opensubtitles", "api_key") or "").strip()
        if self.os_user and self.os_pass and "opensubtitlescom" not in self.names:
            self.names.append("opensubtitlescom")
        self._pool = None

    # -- helpers ------------------------------------------------------------
    def _configs(self):
        cfgs = {}
        if self.os_user and self.os_pass:
            c = {"username": self.os_user, "password": self.os_pass}
            if self.os_key:
                c["apikey"] = self.os_key
            cfgs["opensubtitlescom"] = c
        return cfgs

    def _import(self):
        try:
            import subliminal  # noqa: F401
            from babelfish import Language
            from subliminal.core import ProviderPool
            from subliminal.cache import region
        except ImportError as e:
            raise ProviderDisabled(f"subliminal not installed ({e}). pip install subliminal")
        try:
            region.configure("dogpile.cache.memory", replace_existing_backend=True)
        except Exception:
            pass
        return ProviderPool, Language

    def _language(self, Language, code):
        code = code.lower()
        return Language.fromalpha2(code) if len(code) == 2 else Language(code)

    def _known_names(self, log=None):
        """Configured names that this subliminal version really has (an unknown name would make the
        whole pool fail to start)."""
        try:
            from subliminal.extensions import provider_manager
            known = set(provider_manager.names())
        except Exception:
            return list(self.names)
        bad = [n for n in self.names if n not in known]
        if bad and log:
            log(f"  subliminal: provider(s) not available in this version, ignored: {', '.join(bad)}")
        return [n for n in self.names if n in known]

    def _pool_open(self):
        if self._pool is None:
            ProviderPool, _ = self._import()
            self._pool = ProviderPool(providers=self._known_names(), provider_configs=self._configs())
        return self._pool

    def _video(self, media):
        from subliminal.video import Episode, Movie
        extra = {}
        if media.imdb_id:
            extra["imdb_id"] = media.imdb_id
        try:
            h = opensubtitles_hash(media.path)
            if h:
                extra["hashes"] = {"opensubtitles": h, "opensubtitlescom": h}
            extra["size"] = media.path.stat().st_size
        except OSError:
            pass
        if media.kind == "episode":
            return Episode(str(media.path), media.title, media.season, [media.episode],
                           year=int(media.year) if media.year else None,
                           series_imdb_id=media.series_imdb_id, **extra)
        return Movie(str(media.path), media.title,
                     year=int(media.year) if media.year else None, **extra)

    # -- Provider API -------------------------------------------------------
    def search(self, media, language):
        if not self.names:
            raise ProviderDisabled("no subliminal providers configured")
        _, Language = self._import()
        pool = self._pool_open()
        video = self._video(media)
        subs = pool.list_subtitles(video, {self._language(Language, language)})
        out = []
        for s in subs:
            try:
                matches = s.get_matches(video)
            except Exception:
                matches = set()
            name = (getattr(s, "release_info", None) or getattr(s, "info", None) or str(s))
            out.append(Candidate(
                provider=self.name,
                name=str(name),
                url=f"{s.provider_name}:{s.id}",
                page=getattr(s, "page_link", "") or "",
                author=s.provider_name,
                hi=bool(getattr(s, "hearing_impaired", False)),
                hash_match="hash" in matches,
                lang=language, trust=self.trust, extra=s))
        return out

    def download(self, cand, media):
        pool = self._pool_open()
        sub = cand.extra
        pool.download_subtitle(sub)
        if not sub.content:
            raise ProviderError("subliminal returned no content")
        return sub.content

    def test(self):
        try:
            ProviderPool, _ = self._import()
        except ProviderDisabled as e:
            return False, str(e)
        lines = []
        ok_any = False
        for name in self.names:
            if name not in self._known_names():
                lines.append(f"{name}: not available in this subliminal version")
                continue
            try:
                with ProviderPool(providers=[name], provider_configs=self._configs()) as pool:
                    pool[name]            # lazily initialises (= logs in) the provider
                lines.append(f"{name}: ok")
                ok_any = True
            except Exception as e:  # noqa: BLE001
                lines.append(f"{name}: FAILED ({e})")
        return ok_any, "; ".join(lines)

    def close(self):
        if self._pool is not None:
            try:
                self._pool.terminate()
            except Exception:
                pass
            self._pool = None
