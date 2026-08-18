"""
FastAPI serving endpoint with a Redis-backed session-sequence cache for low-latency next-item lookup.

TODO (build spec step 6):
    - Load the trained sequential transformer at startup.
    - On each request, fetch or update the user's recent session sequence in Redis.
    - Run inference, return top-k next-item recommendations.
    - Measure p95 latency under a bounded load test.
"""

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Sequential Session Recommender", version="0.1.0")


class RecommendRequest(BaseModel):
    user_id: str
    recent_item_ids: list[int]
    k: int = 10


class RecommendResponse(BaseModel):
    user_id: str
    recommended_item_ids: list[int]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest) -> RecommendResponse:
    """Return top-k next-item recommendations for a user's recent session.

    Raises NotImplementedError until the model is loaded and build spec step 6 is implemented.
    """
    raise NotImplementedError("Model loading + inference not yet wired up — see build spec step 6.")
