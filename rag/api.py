from time import perf_counter
from typing import Any, Dict, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from rag.config import REQUEST_ID_HEADER
from rag.query_service import (
    answer_query,
    get_index_health,
    get_index_metadata,
    reload_vector_store,
)
from rag.logging_config import logger, reset_request_id, set_request_id


app = FastAPI(
    title="Production RAG API",
    version="0.1.0",
    description="Operational API for querying the local RAG pipeline.",
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid4())
    token = set_request_id(request_id)
    start_time = perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = (perf_counter() - start_time) * 1000
        logger.exception(
            "HTTP request failed method=%s path=%s duration_ms=%.2f",
            request.method,
            request.url.path,
            duration_ms,
        )
        raise
    else:
        duration_ms = (perf_counter() - start_time) * 1000
        response.headers[REQUEST_ID_HEADER] = request_id
        logger.info(
            "HTTP request completed method=%s path=%s status_code=%s duration_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response
    finally:
        reset_request_id(token)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    filters: Optional[Dict[str, Any]] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    include_sources: bool = True


@app.get("/health")
def health():
    return get_index_health()


@app.get("/metadata")
def metadata():
    return get_index_metadata()


@app.post("/query")
def query(request: QueryRequest):
    try:
        return answer_query(
            request.query,
            filters=request.filters,
            top_k=request.top_k,
            include_sources=request.include_sources,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("Query request failed")
        raise HTTPException(status_code=500, detail="Internal server error") from error


@app.post("/reload")
def reload_index():
    try:
        return reload_vector_store()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("Index reload failed")
        raise HTTPException(status_code=500, detail="Internal server error") from error
