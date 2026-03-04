

# optimizer.py
import os
from math import radians, sin, cos, asin, sqrt
from typing import List, Tuple, Optional, Dict
from collections import defaultdict

from pulp import LpProblem, LpMaximize, LpVariable, lpSum, LpBinary, LpStatus
from ml.predict_tps import predict_tps

try:
    import requests
except Exception:
    requests = None  # optional

# ---- Distance helpers (unchanged) ----
def _parse_latlon(text: str):
    if not text: return None
    try:
        a, b = [p.strip() for p in text.split(",")]
        return float(a), float(b)
    except Exception:
        return None

def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    return R * c

def _google_distance_km(orig: str, dest: str) -> Optional[float]:
    # api_key = os.environ.get("YOUR_GOOGLE_API_KEY")
    api_key = "AIzaSyB0waRs6K__ZyflK3nG4G3K-dmuaQ2uulQ"   # your real API key

    if not api_key or requests is None:
        return None
    try:
        url = "https://maps.googleapis.com/maps/api/distancematrix/json"
        params = {"origins": orig, "destinations": dest, "key": api_key, "units": "metric"}
        data = requests.get(url, params=params, timeout=8).json()
        el = data["rows"][0]["elements"][0]
        if el.get("status") == "OK":
            return el["distance"]["value"] / 1000.0
    except Exception:
        pass
    return None

def distance_km(loc1: str, loc2: str) -> Optional[float]:
    if not loc1 or not loc2:
        return None
    if loc1.strip().lower() == loc2.strip().lower():
        return 0.0
    c1, c2 = _parse_latlon(loc1), _parse_latlon(loc2)
    if c1 and c2:
        return round(_haversine_km(c1[0], c1[1], c2[0], c2[1]), 2)
    g = _google_distance_km(loc1, loc2)
    if g is not None:
        return round(g, 2)
    return None

# ---- Optimization with TPS ----
def optimize_assignments(technicians, jobs) -> List[Tuple[str, str, Optional[float]]]:
    """
    Assign to the technician with the highest predicted Performance Score (TPS).
    Constraints:
      - Each technician: at most 1 job.
      - Each UNIQUE job_id: exactly 1 assignment if any tech matches.
    Returns: [(technician_name, job_id, distance_km_or_None)]
    """
    n_t = len(technicians)
    n_j = len(jobs)

    x = {(i, j): LpVariable(f"x_{i}_{j}", cat=LpBinary) for i in range(n_t) for j in range(n_j)}
    prob = LpProblem("Technician_Assignment", LpMaximize)

    # (1) Precompute skill matches and TPS weights
    matches = {}
    tps_weight = {}
    for j, job in enumerate(jobs):
        reqs = [s.strip().lower() for s in (job.required_skill or "").split("|") if s.strip()]
        for i, t in enumerate(technicians):
            tskills = [s.lower() for s in (getattr(t, "skills", []) or [])]
            ok = (True if not reqs else any(r in tskills for r in reqs))
            matches[(i, j)] = ok
            if not ok:
                tps_weight[(i, j)] = 0.0
            else:
                # distance not used in optimization; pass None
                tps_weight[(i, j)] = float(predict_tps(t, job, distance_km=None))

    # (2) Objective: maximize total TPS
    prob += lpSum(x[(i, j)] * tps_weight[(i, j)] for i in range(n_t) for j in range(n_j))

    # (3) Each tech at most one job
    for i in range(n_t):
        prob += lpSum(x[(i, j)] for j in range(n_j)) <= 1

    # (4) Group rows by job_id → only one assignment across duplicates
    by_id: Dict[str, List[int]] = defaultdict(list)
    for j, job in enumerate(jobs):
        by_id[str(job.job_id)].append(j)

    for jid, j_indices in by_id.items():
        allowed = [(i, j) for j in j_indices for i in range(n_t) if matches[(i, j)]]
        if allowed:
            prob += lpSum(x[p] for p in allowed) == 1
        else:
            for j in j_indices:
                for i in range(n_t):
                    prob += x[(i, j)] == 0

    # (5) Solve and build results
    prob.solve()
    if LpStatus[prob.status] not in ("Optimal", "Feasible"):
        return []

    results: List[Tuple[str, str, Optional[float]]] = []
    for (i, j), var in x.items():
        if var.value() == 1:
            d = distance_km(getattr(technicians[i], "location", ""),
                            getattr(jobs[j], "location", ""))
            results.append((technicians[i].name, jobs[j].job_id, d))
    return results