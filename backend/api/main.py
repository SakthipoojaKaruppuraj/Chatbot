from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.auth.routes import router as auth_router

app = FastAPI(
    title="Product Recommendation Chatbot API",
    description="API for an AI-powered product recommendation chatbot.",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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