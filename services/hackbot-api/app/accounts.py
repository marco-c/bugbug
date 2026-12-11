"""Accounts: the people who trigger runs, one row per person per identity provider."""

from typing import Annotated

from fastapi import Depends, Header, HTTPException
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.connection import get_db
from app.database.models import Account
from app.schemas import Identity, IdentityProvider


async def find_or_create_account(db: AsyncSession, identity: Identity) -> int:
    """Return the ID of this person's account, creating it the first time.

    The nick, name and email the provider reports are kept up to date; missing
    ones leave the stored values alone.
    """
    ids = [identity.id]
    # TODO: drop once the Google accounts keyed on the UI's email are moved to
    # the Google ID.
    if identity.provider == IdentityProvider.google and identity.email:
        ids.append(identity.email.lower())
    same_person = select(Account).where(
        Account.identity_provider == identity.provider,
        Account.external_id.in_(ids),
    )
    account = await db.scalar(same_person)
    if account:
        if identity.nick:
            account.nickname = identity.nick
        if identity.name:
            account.real_name = identity.name
        if identity.email:
            account.email = identity.email
        return account.id

    # Only two requests for the same new person at once can conflict here; the
    # other one has then just created the account, so it is read back.
    account_id = await db.scalar(
        pg_insert(Account)
        .values(
            identity_provider=identity.provider,
            external_id=identity.id,
            nickname=identity.nick,
            real_name=identity.name,
            email=identity.email,
        )
        .on_conflict_do_nothing(index_elements=["identity_provider", "external_id"])
        .returning(Account.id)
    )
    if not account_id:
        account_id = (await db.scalar(same_person)).id
    return account_id


async def get_account_id(
    db: Annotated[AsyncSession, Depends(get_db)],
    requester: Annotated[
        str | None,
        Header(
            alias="Hackbot-Requester",
            description=(
                "The person who triggered the request, as JSON with non-ASCII "
                "characters escaped as `\\uXXXX`: `provider` and `id` (their "
                "stable ID there), and optionally `nick`, `name` and `email`."
            ),
        ),
    ] = None,
) -> int | None:
    """Dependency: the account of the person a request names, if it names one.

    The account is committed here, so it is saved even if the endpoint commits
    nothing, and its row isn't locked while the endpoint works.
    """
    if requester is None:
        return None
    try:
        identity = Identity.model_validate_json(requester)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail="Hackbot-Requester must be JSON with a provider and an id",
        ) from exc
    account_id = await find_or_create_account(db, identity)
    await db.commit()
    return account_id
