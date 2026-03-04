# tools/make_training_template.py
import os, sys, csv
from datetime import datetime

# --- Ensure project root is on sys.path ---
ROOT = os.path.dirname(os.path.dirname(__file__))  # one level up from tools/
sys.path.append(ROOT)

from data_handler import load_technicians, load_jobs
from optimizer import distance_km

DATA_DIR = os.path.join(ROOT, "data")
TECH_FILE = os.path.join(DATA_DIR, "technicians.csv")
JOB_FILE  = os.path.join(DATA_DIR, "jobs.csv")
ASSIGN_FILE = os.path.join(DATA_DIR, "assignments.csv")   # optional
OUT_FILE = os.path.join(DATA_DIR, "training_history.csv")

def idx_by_name(technicians):
    return {t.name: t for t in technicians}

def idx_by_id(jobs):
    return {str(j.job_id): j for j in jobs}

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    techs = load_technicians(TECH_FILE)
    jobs  = load_jobs(JOB_FILE)
    t_by_name = idx_by_name(techs)
    j_by_id   = idx_by_id(jobs)

    rows = []
    used = False

    # try assignments first
    try:
        with open(ASSIGN_FILE, newline='', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                jid = str(row.get("job_id","")).strip()
                tname = row.get("technician_name") or row.get("technician") or ""
                if not jid or not tname: 
                    continue
                job = j_by_id.get(jid)
                tech = t_by_name.get(tname)
                if not job or not tech:
                    continue
                d = distance_km(tech.location, job.location)
                rows.append({
                    "job_id": job.job_id,
                    "job_required_skill": job.required_skill,
                    "job_location": job.location,
                    "job_complexity": getattr(job, "complexity", 3),
                    "job_created_ts": datetime.now().isoformat(timespec="seconds"),
                    "technician_name": tech.name,
                    "tech_skills": "|".join(tech.skills),
                    "tech_location": tech.location,
                    "tech_experience": getattr(tech, "experience", 0),
                    "distance_km": "" if d is None else d,
                    "time_to_complete_min": "",  # fill later
                    "first_time_fix": "",        # fill later
                    "satisfaction": "",          # fill later
                    "rework_needed": ""          # fill later
                })
            used = True
    except FileNotFoundError:
        pass

    # fallback: if no assignments.csv, just list jobs as placeholders
    if not used:
        for j in jobs:
            rows.append({
                "job_id": j.job_id,
                "job_required_skill": j.required_skill,
                "job_location": j.location,
                "job_complexity": getattr(j, "complexity", 3),
                "job_created_ts": datetime.now().isoformat(timespec="seconds"),
                "technician_name": "",
                "tech_skills": "",
                "tech_location": "",
                "tech_experience": "",
                "distance_km": "",
                "time_to_complete_min": "",
                "first_time_fix": "",
                "satisfaction": "",
                "rework_needed": ""
            })

    # write output
    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "job_id","job_required_skill","job_location","job_complexity","job_created_ts",
            "technician_name","tech_skills","tech_location","tech_experience",
            "distance_km","time_to_complete_min","first_time_fix","satisfaction","rework_needed"
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"Wrote {len(rows)} rows to {OUT_FILE}. Now fill outcome columns for completed jobs.")

if __name__ == "__main__":
    main()
