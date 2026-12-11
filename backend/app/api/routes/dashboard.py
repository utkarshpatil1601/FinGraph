from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.postgres import get_db
from app.schemas.dashboard import DashboardSummaryResponse
from app.services.dashboard_service import (
    get_dashboard_analytics,
    get_dashboard_summary,
)


router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/summary", response_model=DashboardSummaryResponse)
def read_dashboard_summary(db: Session = Depends(get_db)):
    return get_dashboard_summary(db)


@router.get("/analytics")
def read_dashboard_analytics(db: Session = Depends(get_db)):
    return get_dashboard_analytics(db)
