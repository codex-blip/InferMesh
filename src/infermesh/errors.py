"""OpenAI-shaped errors: {"error": {"message", "type", "param", "code"}}."""

import math
from typing import Any

import asyncpg
import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError

from infermesh.providers.base import ProviderError

log = structlog.get_logger()


def error_body(
    message: str, type_: str, code: str | None = None, param: str | None = None
) -> dict[str, Any]:
    return {"error": {"message": message, "type": type_, "param": param, "code": code}}


class ApiError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        type_: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers
        self.body = error_body(message, type_, code, param)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(exc.body, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(ProviderError)
    async def _provider_error(_: Request, exc: ProviderError) -> JSONResponse:
        kind = "rate_limit_error" if exc.status_code == 429 else "api_error"
        headers = None
        if exc.retry_after is not None:
            headers = {"Retry-After": str(max(1, math.ceil(exc.retry_after)))}
        return JSONResponse(
            error_body(exc.message, kind, exc.code), status_code=exc.status_code, headers=headers
        )

    async def _dependency_down(_: Request, exc: Exception) -> JSONResponse:
        # Fail closed: without Redis/Postgres we can't check keys or budgets.
        log.error("dependency_unavailable", error=f"{type(exc).__name__}: {exc}")
        body = error_body("a required service is unavailable", "api_error", "service_unavailable")
        return JSONResponse(body, status_code=503, headers={"Retry-After": "5"})

    for exc_type in (RedisError, asyncpg.PostgresError, asyncpg.InterfaceError, OSError):
        app.add_exception_handler(exc_type, _dependency_down)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        return JSONResponse(
            error_body(
                f"{loc}: {first.get('msg', 'invalid request')}" if loc else "invalid request",
                "invalid_request_error",
                "invalid_request",
                loc or None,
            ),
            status_code=400,
        )
