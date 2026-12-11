
from fastapi import FastAPI
from backend.api.routes import router


app = FastAPI(
    title="Product Recommendation Chatbot API",
    description="API for an AI-powered product recommendation chatbot.",
    version="1.0.0"
)


# Register chatbot API routes.
app.include_router(router)


@app.get("/")
def root():

    return {
        "message": "Welcome to the Product Recommendation Chatbot API!",
        "docs": "/docs",
        "health": "/health"
    }
