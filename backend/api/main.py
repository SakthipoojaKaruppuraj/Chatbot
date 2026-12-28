from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.auth.routes import router as auth_router
from backend.config import get_cors_origins

app = FastAPI(
    title="Product Recommendation Chatbot API",
    description="API for an AI-powered product recommendation chatbot.",
    version="1.0.0"
)

# CORS configuration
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