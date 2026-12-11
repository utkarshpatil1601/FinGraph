from fastapi import APIRouter

from app.core.config import settings
from app.db.postgres import check_postgres
from app.services.neo4j_graph_service import Neo4jConfigurationError, _driver

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": settings.app_name,
        "version": settings.app_version,
    }


@router.get("/health/database")
def database_health_check():
    pg_status = "connected"
    try:
        check_postgres()
    except Exception:
        pg_status = "disconnected"

    neo4j_status = "connected"
    try:
        driver = _driver()
        with driver.session() as session:
            session.run("RETURN 1").single()
    except Neo4jConfigurationError:
        neo4j_status = "unconfigured"
    except Exception:
        neo4j_status = "disconnected"

    return {
        "status": "healthy" if pg_status == "connected" else "unhealthy",
        "postgresql": pg_status,
        "neo4j": neo4j_status,
    }
