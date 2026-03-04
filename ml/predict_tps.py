# ml/predict_tps.py
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib

_ARTIF_DIR = Path("ml/artifacts")
_MODEL_PATH = _ARTIF_DIR / "tps_model.joblib"

# Cache the loaded model/artifact to avoid reloading every call
_CACHED = {"loaded": False, "pipe": None, "num_features": None, "cat_features": None}


def _load_artifacts():
    """
    Load the trained artifact. It can be:
      - a dict: {"pipeline": Pipeline, "num_features": [...], "cat_features": [...]}
      - OR (legacy) a bare Pipeline
    """
    if _CACHED["loaded"]:
        return

    if not _MODEL_PATH.exists():
        _CACHED.update({"loaded": True, "pipe": None})
        return

    obj = joblib.load(_MODEL_PATH)

    # New format (from our latest trainer): dict with "pipeline"
    if isinstance(obj, dict) and "pipeline" in obj:
        _CACHED["pipe"] = obj["pipeline"]
        _CACHED["num_features"] = obj.get("num_features", ["tech_experience", "job_complexity", "distance_km", "skill_overlap"])
        _CACHED["cat_features"] = obj.get("cat_features", ["job_required_skill"])
    else:
        # Legacy: bare pipeline
        _CACHED["pipe"] = obj
        _CACHED["num_features"] = ["tech_experience", "job_complexity", "distance_km", "skill_overlap"]
        _CACHED["cat_features"] = ["job_required_skill"]

    _CACHED["loaded"] = True


def _skill_overlap(tech_skills, job_required):
    """
    Count intersection between technician skills and required skills.
    Inputs are strings like "Python|HVAC".
    """
    ts = {s.strip().lower() for s in str(tech_skills or "").split("|") if s.strip()}
    rs = {s.strip().lower() for s in str(job_required or "").split("|") if s.strip()}
    return len(ts & rs) if ts and rs else 0


def _fallback_score(tech, job, distance_km: Optional[float]) -> float:
    """
    If no model is available, use a simple heuristic:
      score = 10*experience + 8*skill_overlap - 0.5*distance_km (if provided)
    """
    exp = float(getattr(tech, "experience", 0) or 0)
    skill_ov = _skill_overlap("|".join(getattr(tech, "skills", []) or []),
                              getattr(job, "required_skill", "") or "")
    dist_pen = 0.0 if distance_km in (None, np.nan) else 0.5 * float(distance_km)
    return 10.0 * exp + 8.0 * skill_ov - dist_pen


def predict_tps(tech, job, distance_km: Optional[float]) -> float:
    """
    Predict the Technician Performance Score (TPS) for a (tech, job) pair.

    - Uses trained pipeline if available (new or legacy artifact format).
    - Falls back to a deterministic heuristic if model is missing.
    - `distance_km` can be None; we’ll impute with 0 for the model.
    """
    _load_artifacts()
    pipe = _CACHED["pipe"]
    if pipe is None:
        return float(_fallback_score(tech, job, distance_km))

    # Build feature row expected by the pipeline/preprocessor
    exp = float(getattr(tech, "experience", 0) or 0)
    comp = float(getattr(job, "complexity", 3) or 3)
    dist = 0.0 if distance_km in (None, "", np.nan) else float(distance_km)
    skill_ov = _skill_overlap("|".join(getattr(tech, "skills", []) or []),
                              getattr(job, "required_skill", "") or "")

    row = {
        "tech_experience": exp,
        "job_complexity": comp,
        "distance_km": dist,
        "skill_overlap": skill_ov,
        "job_required_skill": getattr(job, "required_skill", "") or "",
    }

    X = pd.DataFrame([row])

    try:
        y = pipe.predict(X)
        return float(y[0])
    except Exception as e:
        # If anything goes wrong, use a safe heuristic so optimization can proceed
        print("predict_tps fallback due to error:", e)
        return float(_fallback_score(tech, job, distance_km))
