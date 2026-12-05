from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    runtime = request.app.state.runtime
    checks: dict[str, str] = {}
    status_code = 200

    try:
        await runtime.redis.ping()
        checks["redis"] = "ok"
    except Exception:
        checks["redis"] = "error"
        status_code = 503

    try:
        await runtime.store.client.get_collection(runtime.store.collection_name)
        checks["qdrant"] = "ok"
    except Exception:
        checks["qdrant"] = "error"
        status_code = 503

    return JSONResponse(
        status_code=status_code,
        content={"status": "ok" if status_code == 200 else "error", "checks": checks},
    )

