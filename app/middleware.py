import logging
from collections import Counter, deque
from time import monotonic, perf_counter
from uuid import uuid4

from fastapi import Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp

from app.logger.filters import current_request_id

logger = logging.getLogger(__name__)
REQUEST_ID_HEADER = "X-Request-ID"


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp, limit: int) -> None:
        super().__init__(app)
        self._limit = limit

        self._requests: deque[tuple[float, str]] = deque()
        self._counts: Counter[str] = Counter()

    def _allow_request(self, ip: str) -> bool:
        now = monotonic()
        while self._requests and self._requests[0][0] <= now - 60:
            _, expired_ip = self._requests.popleft()
            self._counts[expired_ip] -= 1
            if self._counts[expired_ip] == 0:
                del self._counts[expired_ip]

        if self._counts[ip] >= self._limit:
            return False

        self._requests.append((now, ip))
        self._counts[ip] += 1
        return True

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        client = request.client
        ip = client.host if client is not None else "unknown"
        if not self._allow_request(ip):
            return JSONResponse({"detail": "Слишком много запросов"}, status_code=429)
        return await call_next(request)


async def assign_request_id_and_log_request(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    started = perf_counter()
    request_id = request.headers.get(REQUEST_ID_HEADER, "").strip() or str(uuid4())
    request.state.request_id = request_id
    token = current_request_id.set(request_id)
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    finally:
        logger.info(
            "method=%s path=%r status=%s duration_ms=%.2f",
            request.method,
            request.url.path,
            status_code,
            (perf_counter() - started) * 1000,
        )
        rag_log_data = getattr(request.state, "rag_log_data", None)
        if rag_log_data is not None:
            rag_event = {
                **rag_log_data,
                "path": request.url.path,
                "status": status_code,
                "refused": rag_log_data["refusal_reason"] is not None,
            }
            logger.info("RAG request", extra={"rag_event": rag_event})
        current_request_id.reset(token)


async def internal_server_error(request: Request, exc: Exception) -> Response:
    return PlainTextResponse(
        "Internal Server Error",
        status_code=500,
        headers={REQUEST_ID_HEADER: request.state.request_id},
    )
