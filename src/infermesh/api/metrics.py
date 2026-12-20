from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from infermesh import telemetry
from infermesh.api.health import circuits

router = APIRouter(tags=["metrics"])


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    """Scraped by Prometheus. Contains key names and costs: don't expose it publicly."""
    # These two describe shared state rather than events, so they are read when asked for.
    for provider, state in (await circuits(request)).items():
        telemetry.CIRCUIT.labels(provider).set(telemetry.CIRCUIT_VALUES[state])
    for provider, healthy in request.app.state.health.snapshot().items():
        telemetry.HEALTHY.labels(provider).set(int(healthy))
    return Response(telemetry.render_metrics(), media_type=CONTENT_TYPE_LATEST)
