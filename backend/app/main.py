from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.accounts import router as accounts_router
from app.api.routes.alerts import router as alerts_router
from app.api.routes.auth import router as auth_router
from app.api.routes.cases import router as cases_router
from app.api.routes.dashboard import router as dashboard_router
from app.api.routes.fraud import router as fraud_router
from app.api.routes.graph import router as graph_router
from app.api.routes.health import router as health_router
from app.api.routes.reports import router as reports_router
from app.api.routes.risk_assessments import router as risk_assessments_router
from app.api.routes.transactions import router as transactions_router
from app.core.config import settings


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Financial fraud detection and investigation platform.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(health_router, prefix="/api/v1")
app.include_router(auth_router, prefix="/api/v1")
app.include_router(transactions_router, prefix="/api/v1")
app.include_router(accounts_router, prefix="/api/v1")
app.include_router(risk_assessments_router, prefix="/api/v1")
app.include_router(alerts_router, prefix="/api/v1")
app.include_router(cases_router, prefix="/api/v1")
app.include_router(reports_router, prefix="/api/v1")
app.include_router(dashboard_router, prefix="/api/v1")
app.include_router(graph_router, prefix="/api/v1")
app.include_router(fraud_router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "message": "Welcome to FinGraph API",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
