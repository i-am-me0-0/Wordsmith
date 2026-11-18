class SubfetchError(Exception):
    """Anything that goes wrong for one video / one candidate."""


class ProviderError(SubfetchError):
    """A provider failed for this request only (retry / try another candidate)."""


class ProviderDisabled(ProviderError):
    """The provider is unusable for the rest of the run (quota, auth, paid plan)."""


class QuotaError(ProviderDisabled):
    pass


class PaidRequiredError(ProviderDisabled):
    pass


class AuthError(ProviderDisabled):
    pass


class StopRequested(Exception):
    """Raised inside the worker when the user presses Stop."""
