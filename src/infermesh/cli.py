"""`python -m infermesh.cli create-key --name demo --daily 1.00`: create an API key
straight in the database, without needing the admin token."""

import argparse
import asyncio
from decimal import Decimal

import asyncpg

from infermesh.auth import KeyStore
from infermesh.config import EnvSettings


async def _create(args: argparse.Namespace) -> None:
    url = EnvSettings().database_url
    if not url:
        raise SystemExit("INFERMESH_DATABASE_URL is not set")
    async with asyncpg.create_pool(url, min_size=1, max_size=1) as pool:
        key, raw = await KeyStore(pool).create(
            {
                "name": args.name,
                "priority": args.priority,
                "daily_budget_usd": args.daily,
                "monthly_budget_usd": args.monthly,
                "rpm_limit": args.rpm,
                "tpm_limit": args.tpm,
            }
        )
    print(f"created key '{key.name}' (id {key.id})\n{raw}\nStore it now: it is not shown again.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="infermesh")
    create = parser.add_subparsers(required=True).add_parser("create-key")
    create.add_argument("--name", required=True)
    create.add_argument("--priority", choices=["high", "normal", "low"], default="normal")
    create.add_argument("--daily", type=Decimal, help="daily budget in USD")
    create.add_argument("--monthly", type=Decimal, help="monthly budget in USD")
    create.add_argument("--rpm", type=int, help="requests per minute")
    create.add_argument("--tpm", type=int, help="tokens per minute")
    asyncio.run(_create(parser.parse_args()))


if __name__ == "__main__":
    main()
