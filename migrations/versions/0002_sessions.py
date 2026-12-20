"""Claude Code sessions and cached tokens."""

from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    op.execute("ALTER TABLE requests ADD COLUMN session_id TEXT, ADD COLUMN cached_tokens INT")


def downgrade() -> None:
    op.execute("ALTER TABLE requests DROP COLUMN session_id, DROP COLUMN cached_tokens")
