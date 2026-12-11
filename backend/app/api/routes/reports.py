from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.postgres import get_db
from app.schemas.case import CaseResponse
from app.schemas.report import InvestigationReportResponse
from app.services.report_service import (
    generate_case_report,
    list_reportable_cases,
)


router = APIRouter(prefix="/reports", tags=["Reports"])


@router.get("", response_model=list[CaseResponse])
def read_reports(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    return list_reportable_cases(db, limit=limit)


@router.get("/{case_id}", response_model=InvestigationReportResponse)
def read_case_report(
    case_id: int,
    db: Session = Depends(get_db),
):
    report = generate_case_report(db, case_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Case not found")
    return report
