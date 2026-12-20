"""API keys and the request ledger."""

from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE api_keys (
            id                 UUID PRIMARY KEY,
            name               TEXT NOT NULL,
            key_hash           TEXT NOT NULL UNIQUE,      -- SHA-256, never the raw key
            priority           TEXT NOT NULL DEFAULT 'normal'
                               CHECK (priority IN ('high', 'normal', 'low')),
            daily_budget_usd   NUMERIC(12,6),             -- NULL = unlimited
            monthly_budget_usd NUMERIC(12,6),
            rpm_limit          INT,
            tpm_limit          INT,
            allowed_models     TEXT[],                    -- NULL = all
            created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
            revoked_at         TIMESTAMPTZ
        )""")
    op.execute("""
        CREATE TABLE requests (
            id                UUID PRIMARY KEY,
            api_key_id        UUID REFERENCES api_keys(id),
            created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
            endpoint          TEXT NOT NULL,
            requested_model   TEXT,
            policy            TEXT,
            provider          TEXT,
            model             TEXT,
            stream            BOOLEAN,
            status            TEXT,                       -- ok | error | rejected | cancelled
            error_code        TEXT,
            attempts          INT,
            fallback_used     BOOLEAN,
            prompt_tokens     INT,
            completion_tokens INT,
            tokens_estimated  BOOLEAN,
            cost_usd          NUMERIC(12,8),
            queue_wait_ms     INT,
            ttft_ms           INT,
            total_ms          INT
        )""")
    op.execute("CREATE INDEX requests_key_time ON requests (api_key_id, created_at)")
    op.execute("CREATE INDEX requests_model_time ON requests (provider, model, created_at)")
    op.execute("CREATE INDEX requests_time ON requests (created_at)")


def downgrade() -> None:
    op.execute("DROP TABLE requests")
    op.execute("DROP TABLE api_keys")
