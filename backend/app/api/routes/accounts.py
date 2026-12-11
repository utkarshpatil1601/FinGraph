from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.postgres import get_db
from app.schemas.account import AccountDetailResponse, AccountSummaryItem
from app.services.account_service import get_account_detail, list_accounts


router = APIRouter(prefix="/accounts", tags=["Accounts"])


@router.get("", response_model=list[AccountSummaryItem])
def read_accounts(
    search: str | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    return list_accounts(db, search=search, offset=offset, limit=limit)


@router.get("/{account_ref}", response_model=AccountDetailResponse)
def read_account_detail(
    account_ref: str,
    db: Session = Depends(get_db),
):
    detail = get_account_detail(db, account_ref)
    if detail is None:
        raise HTTPException(status_code=404, detail="Account not found")
    return detail
