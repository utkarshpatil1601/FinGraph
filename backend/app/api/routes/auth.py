from fastapi import APIRouter
from pydantic import BaseModel


router = APIRouter(prefix="/auth", tags=["Auth"])


class LoginRequest(BaseModel):
    username: str
    password: str = ""


@router.post("/login")
def login(payload: LoginRequest):
    username = payload.username.strip() or "analyst"
    return {
        "access_token": f"fingraph-demo-{username}",
        "token_type": "bearer",
        "user": {
            "username": username,
            "display_name": username.replace(".", " ").title(),
            "role": "Senior Fraud Investigator",
            "workspace": "PaySim Production",
        },
    }


@router.get("/me")
def get_current_user():
    return {
        "username": "analyst",
        "display_name": "Risk Investigator",
        "role": "Senior Fraud Investigator",
        "workspace": "PaySim Production",
    }
