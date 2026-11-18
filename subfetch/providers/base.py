from ..models import Candidate, MediaInfo


class Provider:
    name = "base"
    trust = 0              # small ranking bonus (0-10)

    def __init__(self, cfg):
        self.cfg = cfg
        self.disabled_reason = None

    @property
    def enabled(self):
        return self.disabled_reason is None

    def disable(self, reason):
        self.disabled_reason = reason

    def search(self, media: MediaInfo, language: str) -> list[Candidate]:
        raise NotImplementedError

    def download(self, cand: Candidate, media: MediaInfo) -> bytes:
        raise NotImplementedError

    def test(self) -> tuple[bool, str]:
        return True, "no test available"

    def close(self):
        pass
