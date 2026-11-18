import json
from pathlib import Path


class RejectCache:
    """Candidates that failed quality checks, so retries (and re-runs) never burn the same
    download quota twice."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {}

    @staticmethod
    def _key(media_path, lang):
        return f"{media_path}|{lang}"

    @staticmethod
    def cid(cand):
        return f"{cand.provider}|{cand.url}"

    def rejected(self, media_path, lang):
        return set(self.data.get(self._key(media_path, lang), []))

    def add(self, media_path, lang, cand):
        lst = self.data.setdefault(self._key(media_path, lang), [])
        if self.cid(cand) not in lst:
            lst.append(self.cid(cand))
            self._save()

    def clear(self):
        self.data = {}
        self._save()

    def _save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        except OSError:
            pass


class CheckCache:
    """Result of checking an existing subtitle file, valid while its size + mtime are unchanged."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {}

    def get(self, file_path):
        try:
            st = Path(file_path).stat()
        except OSError:
            return None
        hit = self.data.get(str(file_path))
        if hit and hit.get("size") == st.st_size and hit.get("mtime") == st.st_mtime_ns:
            return hit
        return None

    def put(self, file_path, status, detail="", offset=None, ratio=None, n_cues=0):
        try:
            st = Path(file_path).stat()
        except OSError:
            return
        self.data[str(file_path)] = {"size": st.st_size, "mtime": st.st_mtime_ns,
                                     "status": status, "detail": detail, "offset": offset,
                                     "ratio": ratio, "n_cues": n_cues}
        self._save()

    def forget(self, file_path):
        if self.data.pop(str(file_path), None) is not None:
            self._save()

    def clear(self):
        self.data = {}
        self._save()

    def _save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        except OSError:
            pass
