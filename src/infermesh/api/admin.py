"""Admin API: keys, budgets, usage. Protected by its own token."""

import hmac
import os
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from infermesh.auth import ApiKey, KeyStore, Priority
from infermesh.budget import Budgets
from infermesh.config import AppConfig
from infermesh.errors import ApiError
from infermesh.ledger import Ledger
from infermesh.providers.registry import ProviderRegistry


async def require_admin(request: Request) -> None:
    config: AppConfig = request.app.state.config
    expected = os.environ.get(config.server.admin_token_env, "")
    if expected in ("", "change-me") or request.app.state.keys is None:
        raise ApiError(
            503,
            f"the admin API is off: set {config.server.admin_token_env} to a secret of your own",
            type_="api_error",
            code="admin_disabled",
        )
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    # compare_digest takes equally long wherever the first difference is, so response
    # times don't reveal how much of a guess was right.
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), expected.encode()):
        raise ApiError(
            401, "invalid admin token", type_="authentication_error", code="invalid_admin_token"
        )


router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])

Budget = Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=6)]
Limit = Annotated[int, Field(ge=1, le=2_000_000_000)]


class KeyUpdate(BaseModel):
    """Only the fields sent are changed; null removes a limit."""

    model_config = ConfigDict(extra="forbid")  # a typo like "daily_budget" must not pass

    name: str = Field(default="", min_length=1, max_length=100)
    priority: Priority = "normal"
    daily_budget_usd: Budget | None = None
    monthly_budget_usd: Budget | None = None
    rpm_limit: Limit | None = None
    tpm_limit: Limit | None = None
    allowed_models: list[str] | None = None


class KeyCreate(KeyUpdate):
    name: str = Field(min_length=1, max_length=100)


def _fields(body: KeyUpdate, request: Request) -> dict[str, Any]:
    fields = body.model_dump(exclude_unset=True)
    if fields.get("allowed_models") is not None:
        registry: ProviderRegistry = request.app.state.registry
        # Unknown models raise 404 here, rather than making a key that silently can't work.
        resolved = [registry.resolve(m)[1].qualified_id for m in fields["allowed_models"]]
        fields["allowed_models"] = resolved
    return fields


async def _describe(request: Request, key: ApiKey) -> dict[str, Any]:
    budgets: Budgets = request.app.state.budgets
    return key.model_dump(mode="json") | {"spent_usd": await budgets.spent(key.id)}


def _not_found() -> ApiError:
    return ApiError(404, "no such API key", code="key_not_found")


@router.post("/keys", status_code=201)
async def create_key(body: KeyCreate, request: Request) -> dict[str, Any]:
    store: KeyStore = request.app.state.keys
    key, raw = await store.create(_fields(body, request))
    described = await _describe(request, key)
    return {"key": raw, "note": "store it now: it is not shown again"} | described


@router.get("/keys")
async def list_keys(request: Request) -> dict[str, Any]:
    store: KeyStore = request.app.state.keys
    return {"data": [await _describe(request, k) for k in await store.list()]}


@router.patch("/keys/{key_id}")
async def update_key(key_id: uuid.UUID, body: KeyUpdate, request: Request) -> dict[str, Any]:
    store: KeyStore = request.app.state.keys
    key = await store.update(key_id, _fields(body, request))
    if key is None:
        raise _not_found()
    return await _describe(request, key)


@router.delete("/keys/{key_id}", status_code=204)
async def revoke_key(key_id: uuid.UUID, request: Request) -> None:
    store: KeyStore = request.app.state.keys
    if not await store.revoke(key_id):
        raise _not_found()


def _utc(value: datetime | None) -> datetime | None:
    return value.replace(tzinfo=UTC) if value and value.tzinfo is None else value


@router.get("/usage")
async def usage(
    request: Request,
    group_by: Literal["key", "model", "provider", "policy", "status", "session", "day"] = "model",
    start: Annotated[datetime | None, Query(alias="from")] = None,
    end: Annotated[datetime | None, Query(alias="to", description="exclusive")] = None,
) -> dict[str, Any]:
    ledger: Ledger = request.app.state.ledger
    return {"group_by": group_by, "data": await ledger.usage(group_by, _utc(start), _utc(end))}
