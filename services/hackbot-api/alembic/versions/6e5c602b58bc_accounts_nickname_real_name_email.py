"""Store the nickname, real name and email of accounts.

Revision ID: 6e5c602b58bc
Revises: 02fe6380cd33
Create Date: 2026-12-10 15:02:55.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "6e5c602b58bc"
down_revision: Union[str, Sequence[str], None] = "02fe6380cd33"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # `nickname` replaces `username`, which the previous release still writes
    # while this one deploys, so it is dropped in a later migration.
    op.add_column("accounts", sa.Column("nickname", sa.String(), nullable=True))
    op.add_column("accounts", sa.Column("real_name", sa.String(), nullable=True))
    op.add_column("accounts", sa.Column("email", sa.String(), nullable=True))

    # Google accounts made from the UI's email hold that email as their ID.
    op.execute(
        """
        UPDATE accounts
        SET email = external_id, nickname = split_part(external_id, '@', 1)
        WHERE identity_provider = 'google' AND strpos(external_id, '@') > 0
        """
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("accounts", "email")
    op.drop_column("accounts", "real_name")
    op.drop_column("accounts", "nickname")
