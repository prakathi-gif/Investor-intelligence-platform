from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from database.monitoring import get_monitoring_summary, record_feedback

router = APIRouter()


class FeedbackRequest(BaseModel):
    query_id: int
    feedback: Literal["up", "down"]


@router.post("/feedback")
def submit_feedback(request: FeedbackRequest):
    updated = record_feedback(request.query_id, request.feedback)
    if not updated:
        raise HTTPException(status_code=404, detail="Query log entry not found")
    return {"status": "ok", "query_id": request.query_id, "feedback": request.feedback}


@router.get("/monitoring")
def monitoring_metrics():
    return get_monitoring_summary()
