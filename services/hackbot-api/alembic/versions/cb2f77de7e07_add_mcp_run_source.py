"""Add mcp run source.

Revision ID: cb2f77de7e07
Revises: 6e5c602b58bc
Create Date: 2026-12-18 21:50:12.000000

"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "cb2f77de7e07"
down_revision: Union[str, Sequence[str], None] = "6e5c602b58bc"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add mcp (services/hackbot-mcp) as a run source."""
    op.execute("ALTER TYPE source ADD VALUE 'mcp'")


def downgrade() -> None:
    """Downgrade schema."""
