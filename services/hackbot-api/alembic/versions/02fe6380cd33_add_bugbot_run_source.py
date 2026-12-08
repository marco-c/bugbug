"""Add bugbot run source.

Revision ID: 02fe6380cd33
Revises: d2e6b8f4a1c9
Create Date: 2026-12-04 11:36:49.232992

"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "02fe6380cd33"
down_revision: Union[str, Sequence[str], None] = "d2e6b8f4a1c9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add bugbot as a run source."""
    op.execute("ALTER TYPE source ADD VALUE 'bugbot'")


def downgrade() -> None:
    """Downgrade schema."""
