
# data_handler.py
import csv
import os
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime
from models import Technician, Job

# ---------- Loaders ----------
def load_technicians(filepath: str) -> List[Technician]:
    technicians: List[Technician] = []
    try:
        with open(filepath, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                skills = [s.strip() for s in (row.get('skills','') or '').split('|') if s.strip()]
                technicians.append(Technician(
                    name=row.get('name',''),
                    skills=skills,
                    location=row.get('location',''),
                    experience=int(row.get('experience', 0) or 0)
                ))
    except FileNotFoundError:
        pass
    return technicians

def load_jobs(filepath: str) -> List[Job]:
    jobs: List[Job] = []
    try:
        with open(filepath, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                jobs.append(Job(
                    job_id=row.get('job_id',''),
                    required_skill=row.get('required_skill',''),
                    location=row.get('location',''),
                    complexity=int(row.get('complexity', 3) or 3)
                ))
    except FileNotFoundError:
        pass
    return jobs

# ---------- Savers ----------
def save_technicians(filepath: str, technicians: List[Technician]) -> None:
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, mode='w', newline='', encoding='utf-8') as file:
        fieldnames = ['name', 'skills', 'location', 'experience']
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for t in technicians:
            writer.writerow({
                'name': t.name,
                'skills': '|'.join(t.skills),
                'location': t.location,
                'experience': int(getattr(t, 'experience', 0))
            })

def save_jobs(filepath: str, jobs: List[Job]) -> None:
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, mode='w', newline='', encoding='utf-8') as file:
        fieldnames = ['job_id', 'required_skill', 'location', 'complexity']
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for j in jobs:
            writer.writerow({
                'job_id': j.job_id,
                'required_skill': j.required_skill,
                'location': j.location,
                'complexity': int(getattr(j, 'complexity', 3))
            })

def save_assignments(filepath: str, assignments: List[Tuple[str, str, Optional[float]]]) -> None:
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, mode='w', newline='', encoding='utf-8') as file:
        fieldnames = ['technician_name', 'job_id', 'distance_km']
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for tech_name, job_id, dist in assignments:
            writer.writerow({
                'technician_name': tech_name,
                'job_id': job_id,
                'distance_km': "" if dist is None else dist
            })

# ---------- Training history (NEW) ----------
TRAINING_FIELDS = [
    "job_id","job_required_skill","job_location","job_complexity","job_created_ts",
    "technician_name","tech_skills","tech_location","tech_experience",
    "distance_km","time_to_complete_min","first_time_fix","satisfaction","rework_needed"
]

def append_training_history(filepath: str, row: Dict[str, Any]) -> None:
    """
    Append a completed-job row to training_history.csv. Writes header if file doesn't exist.
    Expects keys in TRAINING_FIELDS (missing keys will be written as empty).
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    file_exists = os.path.exists(filepath)
    # re-order & fill missing keys
    out = {k: row.get(k, "") for k in TRAINING_FIELDS}
    with open(filepath, mode='a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=TRAINING_FIELDS)
        if not file_exists:
            w.writeheader()
        w.writerow(out)

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")
