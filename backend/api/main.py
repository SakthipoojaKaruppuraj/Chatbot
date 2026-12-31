
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.auth.routes import router as auth_router
from backend.config import get_cors_origins, logger

app = FastAPI(
    title="Product Recommendation Chatbot API",
    description="API for an AI-powered product recommendation chatbot.",
    version="1.0.0"
)

@app.middleware("http")
async def log_api_requests(request: Request, call_next):
    start_time = time.perf_counter()

    try:
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start_time) * 1000

        log_method = logger.warning if response.status_code >= 400 else logger.info

        log_method(
            "API request | method=%s path=%s status=%s duration_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )

        return response

    except Exception:
        duration_ms = (time.perf_counter() - start_time) * 1000
        logger.exception(
            "API request failed | method=%s path=%s duration_ms=%.2f",
            request.method,
            request.url.path,
            duration_ms,
        )
        raise


app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(router)
app.include_router(auth_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to the Product Recommendation Chatbot API!",
        "docs": "/docs",
        "health": "/health"
    }
