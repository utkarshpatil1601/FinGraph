from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db.postgres import get_db
from app.schemas.case import (
    CaseCreate,
    CaseDetailResponse,
    CaseResponse,
    CaseUpdate,
)
from app.services.case_service import (
    create_case,
    get_case,
    list_cases,
    update_case,
)


router = APIRouter(prefix="/cases", tags=["Cases"])


@router.get("", response_model=list[CaseResponse])
def read_cases(
    status_filter: str | None = Query(default=None, alias="status"),
    priority: str | None = None,
    decision: str | None = None,
    search: str | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    return list_cases(
        db,
        status=status_filter,
        priority=priority,
        decision=decision,
        search=search,
        offset=offset,
        limit=limit,
    )


@router.post(
    "",
    response_model=CaseResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_case(
    payload: CaseCreate,
    db: Session = Depends(get_db),
):
    try:
        return create_case(db, payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{case_id}", response_model=CaseDetailResponse)
def read_case(
    case_id: int,
    db: Session = Depends(get_db),
):
    case = get_case(db, case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    return case


@router.put("/{case_id}", response_model=CaseDetailResponse)
@router.patch("/{case_id}", response_model=CaseDetailResponse)
def modify_case(
    case_id: int,
    payload: CaseUpdate,
    db: Session = Depends(get_db),
):
    case = update_case(db, case_id, payload)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    return case
