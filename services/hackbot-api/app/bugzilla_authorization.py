"""Authorization checks for Bugzilla webhook actors."""

from typing import TYPE_CHECKING

from cachetools import TTLCache

if TYPE_CHECKING:
    from bugzilla_client import BugzillaClient


class BugzillaAuthorizer:
    """Cache-backed per-user authorization checks against a Bugzilla group."""

    def __init__(
        self,
        client: BugzillaClient,
        authorized_group_name: str,
        *,
        cache_ttl_seconds: int = 300,
        cache_maxsize: int = 4096,
    ) -> None:
        self._client = client
        self._authorized_group_name = authorized_group_name
        self._cache: TTLCache[str, bool] = TTLCache(
            maxsize=cache_maxsize,
            ttl=cache_ttl_seconds,
        )

    async def is_authorized(self, login: str) -> bool:
        """Return whether a Bugzilla login belongs to the authorized group."""
        login = login.lower()

        cached = self._cache.get(login)
        if cached is not None:
            return cached

        authorized = await self._is_user_in_group(login, self._authorized_group_name)
        self._cache[login] = authorized
        return authorized

    async def _is_user_in_group(self, login: str, group_name: str) -> bool:
        """Return whether a Bugzilla account exists and belongs to a group."""
        # Permissive reports an unknown login in ``faults`` instead of failing
        # the request, so it maps to "not authorized", not a 500.
        response = await self._client.users.get(
            names=[login], groups=[group_name], permissive=True
        )
        return bool(response.data.get("users"))
