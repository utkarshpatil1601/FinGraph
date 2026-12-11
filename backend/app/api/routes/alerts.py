from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db.postgres import get_db
from app.schemas.alert import (
    AlertCreate,
    AlertResponse,
    AlertStatusUpdate,
)
from app.services.alert_service import (
    create_alert,
    get_alert,
    list_alerts,
    update_alert_status,
)


router = APIRouter(
    prefix="/alerts",
    tags=["Alerts"],
)


@router.post(
    "",
    response_model=AlertResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_alert(
    payload: AlertCreate,
    db: Session = Depends(get_db),
):
    alert = create_alert(db, payload)

    if alert is None:
        raise HTTPException(
            status_code=404,
            detail="Transaction not found",
        )

    return alert



@router.get(
    "",
    response_model=list[AlertResponse],
)
def read_alerts(
    status_filter: str | None = Query(
        default=None,
        alias="status",
    ),
    severity: str | None = None,
    transaction_id: int | None = Query(default=None, gt=0),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    return list_alerts(
        db,
        status=status_filter,
        severity=severity,
        offset=offset,
        limit=limit,
        transaction_id=transaction_id,
    )


@router.get(
    "/{alert_id}",
    response_model=AlertResponse,
)
def read_alert(
    alert_id: int,
    db: Session = Depends(get_db),
):
    alert = get_alert(db, alert_id)

    if alert is None:
        raise HTTPException(
            status_code=404,
            detail="Alert not found",
        )

    return alert


@router.patch(
    "/{alert_id}/status",
    response_model=AlertResponse,
)
def change_alert_status(
    alert_id: int,
    payload: AlertStatusUpdate,
    db: Session = Depends(get_db),
):
    alert = update_alert_status(
        db,
        alert_id,
        payload.status,
    )

    if alert is None:
        raise HTTPException(
            status_code=404,
            detail="Alert not found",
        )

    return alert
