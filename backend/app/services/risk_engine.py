import math


RISK_BAND_LOWER_BOUNDS = {
    "LOW": 0.0,
    "MEDIUM": 0.40,
    "HIGH": 0.70,
}


def classify_risk(score: float) -> str:
    """Map a probability in [0, 1] to the project's risk bands."""
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("risk score must be a finite value between 0 and 1")

    if score >= RISK_BAND_LOWER_BOUNDS["HIGH"]:
        return "HIGH"
    if score >= RISK_BAND_LOWER_BOUNDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"


def threshold_for_risk_level(risk_level: str) -> float:
    """Return the lower-bound probability threshold for a risk band."""
    try:
        return RISK_BAND_LOWER_BOUNDS[risk_level]
    except KeyError as exc:
        raise ValueError(f"unknown risk level: {risk_level}") from exc