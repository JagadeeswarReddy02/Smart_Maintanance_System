
# app.py
import os, json, subprocess
from datetime import datetime
import dash
from dash import dcc, html, dash_table, Input, Output, State, ctx
import dash_bootstrap_components as dbc

from data_handler import (
    load_technicians, load_jobs,
    save_technicians, save_jobs, save_assignments,
    append_training_history, now_iso
)
from optimizer import optimize_assignments, distance_km
from models import Technician, Job

# ---- Paths ----
DATA_DIR = "data"
TECH_FILE = os.path.join(DATA_DIR, "technicians.csv")
JOB_FILE = os.path.join(DATA_DIR, "jobs.csv")
ASSIGN_FILE = os.path.join(DATA_DIR, "assignments.csv")
TRAIN_FILE = os.path.join(DATA_DIR, "training_history.csv")
MODEL_DIR = "ml/artifacts"
MODEL_PATH = os.path.join(MODEL_DIR, "tps_model.joblib")
META_PATH = os.path.join(MODEL_DIR, "tps_meta.json")

# ---- Dash App ----
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], suppress_callback_exceptions=True)
app.title = "Smart Maintenance Assignment System"

# ---- Helpers ----
def _rows_from_techs(techs):
    return [{
        "name": t.name,
        "skills": "|".join(t.skills),
        "location": t.location,
        "experience": int(getattr(t, "experience", 0))
    } for t in techs]

def _rows_from_jobs(jobs):
    return [{
        "job_id": j.job_id,
        "required_skill": j.required_skill,
        "location": j.location,
        "complexity": int(getattr(j, "complexity", 3))
    } for j in jobs]

def _techs_from_rows(rows):
    techs = []
    for r in rows or []:
        skills = [s.strip() for s in str(r.get("skills","")).split("|") if s.strip()]
        techs.append(Technician(
            name=str(r.get("name","")).strip(),
            skills=skills,
            location=str(r.get("location","")).strip(),
            experience=int(r.get("experience", 0) or 0)
        ))
    return techs

def _jobs_from_rows(rows):
    jobs = []
    for r in rows or []:
        jobs.append(Job(
            job_id=str(r.get("job_id","")).strip(),
            required_skill=str(r.get("required_skill","")).strip(),
            location=str(r.get("location","")).strip(),
            complexity=int(r.get("complexity", 3) or 3)
        ))
    return jobs

def _read_model_status():
    """Return (label_text, badge_class)."""
    if os.path.exists(MODEL_PATH):
        r2 = None
        if os.path.exists(META_PATH):
            try:
                with open(META_PATH, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                r2 = meta.get("cv_r2_mean", None)
            except Exception:
                r2 = None
        ts = datetime.fromtimestamp(os.path.getmtime(MODEL_PATH)).strftime("%Y-%m-%d %H:%M")
        # treat NaN like missing
        if r2 is None or (isinstance(r2, float) and (r2 != r2)):
            return f"Using ML ✅ (last trained {ts})", "badge bg-success"
        return f"Using ML ✅ (R²={r2:.2f}, {ts})", "badge bg-success"
    return "Fallback ⛔ (no model yet)", "badge bg-secondary"

technicians = load_technicians(TECH_FILE)
jobs = load_jobs(JOB_FILE)

# ---- Modals (Add Technician / Add Job) ----
tech_modal = dbc.Modal(
    id="tech-modal", is_open=False, centered=True, children=[
        dbc.ModalHeader(dbc.ModalTitle("Add Technician")),
        dbc.ModalBody([
            dbc.Row([
                dbc.Col([dbc.Label("Name"), dbc.Input(id="tech-name", placeholder="e.g., Jagadeesh", type="text")], md=6),
                dbc.Col([dbc.Label("Experience (years)"), dbc.Input(id="tech-exp", placeholder="e.g., 5", type="number", min=0, step=1, value=0)], md=6),
            ], className="g-3"),
            dbc.Row([dbc.Col([dbc.Label("Skills (| separated)"), dbc.Input(id="tech-skills", placeholder="e.g., Python|Java", type="text")], md=12)], className="g-3"),
            dbc.Row([dbc.Col([dbc.Label("Location (prefer 'lat,lon' for distance)"), dbc.Input(id="tech-location", placeholder="e.g., 53.35,-6.26 or Dublin", type="text")], md=12)], className="g-3"),
            html.Div(id="tech-form-error", className="text-danger mt-2")
        ]),
        dbc.ModalFooter([dbc.Button("Cancel", id="tech-cancel", color="secondary", className="me-2"), dbc.Button("Save", id="tech-save", color="primary")]),
    ]
)

job_modal = dbc.Modal(
    id="job-modal", is_open=False, centered=True, children=[
        dbc.ModalHeader(dbc.ModalTitle("Add Job")),
        dbc.ModalBody([
            dbc.Row([
                dbc.Col([dbc.Label("Job ID"), dbc.Input(id="job-id", placeholder="e.g., 101", type="text")], md=6),
                dbc.Col([dbc.Label("Complexity (1–5)"), dbc.Input(id="job-complexity", placeholder="3", type="number", min=1, max=5, step=1, value=3)], md=6),
            ], className="g-3"),
            dbc.Row([dbc.Col([dbc.Label("Required Skill(s)"), dbc.Input(id="job-req", placeholder="e.g., Python|HVAC", type="text")], md=12)], className="g-3"),
            dbc.Row([dbc.Col([dbc.Label("Location (prefer 'lat,lon' for distance)"), dbc.Input(id="job-location", placeholder="e.g., 53.35,-6.26 or Galway", type="text")], md=12)], className="g-3"),
            html.Div(id="job-form-error", className="text-danger mt-2")
        ]),
        dbc.ModalFooter([dbc.Button("Cancel", id="job-cancel", color="secondary", className="me-2"), dbc.Button("Save", id="job-save", color="primary")]),
    ]
)

# ---- Layout ----
app.layout = html.Div(className="container py-4", children=[
    dcc.Store(id="assign-store", data=[]),
    # One-time tick so we can init model badge within the same callback as "Train Model"
    dcc.Interval(id="init-tick", interval=200, n_intervals=0, max_intervals=1),

    html.H2("Smart Maintenance Assignment System", className="mb-2"),

    # Header row: actions + model status badge
    html.Div(className="d-flex align-items-center mb-3", children=[
        dbc.Button("Reload CSVs", id="reload", color="secondary", outline=True, className="me-2"),
        dbc.Button("Save Tables to CSV", id="save-csvs", color="primary", outline=True, className="me-2"),
        dbc.Button("Run Optimization", id="run", color="success", className="me-2"),
        dbc.Button("Export Assignments CSV", id="export", color="warning", className="me-3"),
        dbc.Button("Train Model", id="train-model", color="info", outline=True, className="me-3"),
        html.Span(id="model-badge", className=_read_model_status()[1], children=_read_model_status()[0]),
        html.Span(id="flash", className="ms-3 text-success fw-semibold")
    ]),

    dbc.Alert(
        "Assignment rule: select the best technician (based on your objective/ML). "
        "Distance is shown for info; logging a completion will automatically append to training_history.csv.",
        color="secondary"
    ),

    dcc.Tabs(id="tabs", value="data", children=[
        dcc.Tab(label="Technicians & Jobs", value="data", children=[
            html.Div(className="row mt-3", children=[
                html.Div(className="col-md-6", children=[
                    html.H5("Technicians"),
                    dash_table.DataTable(
                        id="tech-table",
                        data=_rows_from_techs(technicians),
                        columns=[
                            {"name":"Name", "id":"name", "editable":True},
                            {"name":"Skills (| separated)", "id":"skills", "editable":True},
                            {"name":"Location", "id":"location", "editable":True},
                            {"name":"Experience (yrs)", "id":"experience", "editable":True, "type":"numeric"},
                        ],
                        editable=True, row_deletable=True,
                        style_table={"height":"400px", "overflowY":"auto"},
                        style_cell={"fontFamily":"Inter, system-ui", "fontSize":"14px"},
                        page_size=999
                    ),
                    dbc.Button("Add Technician", id="open-tech-modal", color="secondary", outline=True, size="sm", className="mt-2")
                ]),
                html.Div(className="col-md-6", children=[
                    html.H5("Jobs"),
                    dash_table.DataTable(
                        id="job-table",
                        data=_rows_from_jobs(jobs),
                        columns=[
                            {"name":"Job ID", "id":"job_id", "editable":True},
                            {"name":"Required Skill(s)", "id":"required_skill", "editable":True},
                            {"name":"Location", "id":"location", "editable":True},
                            {"name":"Complexity (1–5)", "id":"complexity", "editable":True, "type":"numeric"},
                        ],
                        editable=True, row_deletable=True,
                        style_table={"height":"400px", "overflowY":"auto"},
                        style_cell={"fontFamily":"Inter, system-ui", "fontSize":"14px"},
                        page_size=999
                    ),
                    dbc.Button("Add Job", id="open-job-modal", color="secondary", outline=True, size="sm", className="mt-2")
                ])
            ]),
            tech_modal,
            job_modal
        ]),
        dcc.Tab(label="Results", value="results", children=[
            html.Div(className="mt-3", children=[
                dash_table.DataTable(
                    id="assign-table",
                    data=[],
                    columns=[
                        {"name":"Technician", "id":"technician"},
                        {"name":"Job ID", "id":"job_id"},
                        {"name":"Distance (km)", "id":"distance"},
                    ],
                    style_table={"height":"450px", "overflowY":"auto"},
                    style_cell={"fontFamily":"Inter, system-ui", "fontSize":"14px"},
                    page_size=999
                ),
                html.Ul(id="assign-list", className="mt-3")
            ])
        ]),
        dcc.Tab(label="Log Completion", value="log", children=[
            html.Div(className="row mt-3 g-3", children=[
                html.Div(className="col-md-4", children=[
                    html.Label("Job (from latest assignments)"),
                    dcc.Dropdown(id="log-job-id", options=[], placeholder="Select Job ID"),
                ]),
                html.Div(className="col-md-4", children=[
                    html.Label("Technician"),
                    dcc.Dropdown(id="log-tech-name", options=[], placeholder="Select Technician"),
                ]),
                html.Div(className="col-md-4", children=[
                    html.Label("Time to complete (minutes)"),
                    dcc.Input(id="log-ttc", type="number", min=1, step=1, placeholder="e.g., 45", className="form-control"),
                ]),
                html.Div(className="col-md-4", children=[
                    html.Label("First-time fix"),
                    dcc.Dropdown(id="log-ftf", options=[{"label":"Yes","value":1},{"label":"No","value":0}], placeholder="Select")
                ]),
                html.Div(className="col-md-4", children=[
                    html.Label("Satisfaction (1–5)"),
                    dcc.Input(id="log-sat", type="number", min=1, max=5, step=1, placeholder="e.g., 5", className="form-control"),
                ]),
                html.Div(className="col-md-4", children=[
                    html.Label("Rework needed"),
                    dcc.Dropdown(id="log-rework", options=[{"label":"No","value":0},{"label":"Yes","value":1}], placeholder="Select")
                ]),
                html.Div(className="col-md-12", children=[
                    html.Button("Append to training_history.csv", id="log-submit", className="btn btn-primary"),
                    # transient message area
                    html.Span(id="log-flash", className="ms-3 fw-semibold"),
                    # interval that clears the message after ~2s (kept disabled until needed)
                    dcc.Interval(id="log-flash-clear", interval=2000, disabled=True)
                ])
            ])
        ])
    ])
])

# ------------- Add Technician Modal logic -------------
@app.callback(
    Output("tech-modal", "is_open"),
    [Input("open-tech-modal", "n_clicks"),
     Input("tech-cancel", "n_clicks"),
     Input("tech-save", "n_clicks")],
    [State("tech-modal", "is_open")],
    prevent_initial_call=True
)
def toggle_tech_modal(open_click, cancel_click, save_click, is_open):
    trig = ctx.triggered_id
    if trig in ("open-tech-modal", "tech-cancel", "tech-save"):
        return not is_open
    return is_open

@app.callback(
    Output("tech-table", "data", allow_duplicate=True),
    Output("tech-form-error", "children"),
    Output("tech-name", "value"),
    Output("tech-skills", "value"),
    Output("tech-location", "value"),
    Output("tech-exp", "value"),
    Input("tech-save", "n_clicks"),
    State("tech-name", "value"),
    State("tech-skills", "value"),
    State("tech-location", "value"),
    State("tech-exp", "value"),
    State("tech-table", "data"),
    prevent_initial_call=True
)
def save_new_technician(_, name, skills, location, exp, rows):
    rows = rows or []
    if not name or not skills:
        return dash.no_update, "Name and Skills are required.", dash.no_update, dash.no_update, dash.no_update, dash.no_update
    try:
        exp_val = int(exp or 0)
    except Exception:
        return dash.no_update, "Experience must be a number.", dash.no_update, dash.no_update, dash.no_update, dash.no_update
    rows.append({"name": name.strip(), "skills": str(skills or "").strip(), "location": str(location or "").strip(), "experience": exp_val})
    return rows, "", "", "", "", 0

# ------------- Add Job Modal logic -------------
@app.callback(
    Output("job-modal", "is_open"),
    [Input("open-job-modal", "n_clicks"),
     Input("job-cancel", "n_clicks"),
     Input("job-save", "n_clicks")],
    [State("job-modal", "is_open")],
    prevent_initial_call=True
)
def toggle_job_modal(open_click, cancel_click, save_click, is_open):
    trig = ctx.triggered_id
    if trig in ("open-job-modal", "job-cancel", "job-save"):
        return not is_open
    return is_open

@app.callback(
    Output("job-table", "data", allow_duplicate=True),
    Output("job-form-error", "children"),
    Output("job-id", "value"),
    Output("job-req", "value"),
    Output("job-location", "value"),
    Output("job-complexity", "value"),
    Input("job-save", "n_clicks"),
    State("job-id", "value"),
    State("job-req", "value"),
    State("job-location", "value"),
    State("job-complexity", "value"),
    State("job-table", "data"),
    prevent_initial_call=True
)
def save_new_job(_, jid, req, location, complexity, rows):
    rows = rows or []
    if not jid or not req:
        return dash.no_update, "Job ID and Required Skill(s) are required.", dash.no_update, dash.no_update, dash.no_update, dash.no_update
    try:
        comp = int(complexity or 3)
        if comp < 1 or comp > 5:
            raise ValueError
    except Exception:
        return dash.no_update, "Complexity must be an integer 1–5.", dash.no_update, dash.no_update, dash.no_update, dash.no_update
    rows.append({"job_id": str(jid).strip(), "required_skill": str(req or "").strip(), "location": str(location or "").strip(), "complexity": comp})
    return rows, "", "", "", "", 3

# ---- Save/reload CSVs ----
@app.callback(
    Output("flash", "children", allow_duplicate=True),
    Input("save-csvs", "n_clicks"),
    State("tech-table", "data"),
    State("job-table", "data"),
    prevent_initial_call=True
)
def save_tables(_, tech_rows, job_rows):
    os.makedirs(DATA_DIR, exist_ok=True)
    save_technicians(TECH_FILE, _techs_from_rows(tech_rows))
    save_jobs(JOB_FILE, _jobs_from_rows(job_rows))
    return "Saved tables to CSV."

@app.callback(
    Output("tech-table", "data", allow_duplicate=True),
    Output("job-table", "data", allow_duplicate=True),
    Input("reload", "n_clicks"),
    prevent_initial_call=True
)
def reload_from_csv(_):
    t = load_technicians(TECH_FILE)
    j = load_jobs(JOB_FILE)
    return _rows_from_techs(t), _rows_from_jobs(j)

# ---- Run optimization & store results ----
@app.callback(
    Output("assign-table", "data"),
    Output("assign-list", "children"),
    Output("tabs", "value", allow_duplicate=True),
    Output("flash", "children", allow_duplicate=True),
    Output("assign-store", "data"),
    Input("run", "n_clicks"),
    State("tech-table", "data"),
    State("job-table", "data"),
    prevent_initial_call=True
)
def run_optimization(_, tech_rows, job_rows):
    techs = _techs_from_rows(tech_rows or [])
    jobs_ = _jobs_from_rows(job_rows or [])
    results = optimize_assignments(techs, jobs_)  # [(tech, job_id, dist)]
    table_data = [{"technician": t, "job_id": j, "distance": (d if d is not None else "N/A")} for (t, j, d) in results]
    list_items = [html.Li(f"👷 {t} → 📌 Job {j} — {(str(d)+' km') if d is not None else 'N/A'}") for (t, j, d) in results]
    return table_data, list_items, "results", "Optimization complete.", results

# ---- Export assignments ----
@app.callback(
    Output("flash", "children", allow_duplicate=True),
    Input("export", "n_clicks"),
    State("assign-table", "data"),
    prevent_initial_call=True
)
def export_assignments_clicked(_, assign_rows):
    os.makedirs(DATA_DIR, exist_ok=True)
    tuples = [(r["technician"], r["job_id"], None if r["distance"] in ("", "N/A") else r["distance"]) for r in (assign_rows or [])]
    save_assignments(ASSIGN_FILE, tuples)
    return f"Assignments exported to {ASSIGN_FILE}."

# ---- Populate Log Completion dropdowns ----
@app.callback(
    Output("log-job-id", "options"),
    Output("log-tech-name", "options"),
    Input("assign-store", "data"),
    prevent_initial_call=False
)
def populate_log_options(assignments):
    assignments = assignments or []
    job_ids = sorted({j for (_, j, _) in assignments})
    techs   = sorted({t for (t, _, _) in assignments})
    return ([{"label": j, "value": j} for j in job_ids], [{"label": t, "value": t} for t in techs])

@app.callback(
    Output("log-tech-name", "value"),
    Input("log-job-id", "value"),
    State("assign-store", "data"),
    prevent_initial_call=True
)
def autofill_tech_for_job(job_id, assignments):
    if not job_id or not assignments:
        return None
    for (t, j, _) in assignments:
        if str(j) == str(job_id):
            return t
    return None

# ---- Append to training_history.csv (show success for ~2s) ----
@app.callback(
    Output("log-flash", "children"),
    Output("log-flash-clear", "disabled"),
    Input("log-submit", "n_clicks"),
    State("log-job-id", "value"),
    State("log-tech-name", "value"),
    State("log-ttc", "value"),
    State("log-ftf", "value"),
    State("log-sat", "value"),
    State("log-rework", "value"),
    State("tech-table", "data"),
    State("job-table", "data"),
    prevent_initial_call=True
)
def append_training_row(_, job_id, tech_name, ttc, ftf, sat, rework, tech_rows, job_rows):
    # Validate
    if not (job_id and tech_name and ttc is not None):
        return dbc.Alert("Please select Job, Technician, and enter time to complete.", color="danger", className="py-1 px-2 mb-0"), False

    techs = _techs_from_rows(tech_rows or [])
    jobs_ = _jobs_from_rows(job_rows or [])
    tech = next((t for t in techs if t.name == tech_name), None)
    job  = next((j for j in jobs_ if str(j.job_id) == str(job_id)), None)
    if not tech or not job:
        return dbc.Alert("Selected job/technician not found in tables.", color="danger", className="py-1 px-2 mb-0"), False

    dist = distance_km(tech.location, job.location)
    row = {
        "job_id": job.job_id, "job_required_skill": job.required_skill, "job_location": job.location,
        "job_complexity": int(getattr(job, "complexity", 3)), "job_created_ts": now_iso(),
        "technician_name": tech.name, "tech_skills": "|".join(tech.skills),
        "tech_location": tech.location, "tech_experience": int(getattr(tech, "experience", 0)),
        "distance_km": "" if dist is None else dist, "time_to_complete_min": int(ttc),
        "first_time_fix": "" if ftf is None else int(ftf),
        "satisfaction": "" if sat is None else int(sat),
        "rework_needed": "" if rework is None else int(rework)
    }
    append_training_history(TRAIN_FILE, row)
    # Enable the interval so it clears the message in ~2s
    return dbc.Alert("✅ Appended to training_history.csv", color="success", className="py-1 px-2 mb-0"), False

# ---- Clear the transient message after the interval ticks once (duplicate-safe) ----
@app.callback(
    Output("log-flash", "children", allow_duplicate=True),
    Output("log-flash-clear", "disabled", allow_duplicate=True),
    Input("log-flash-clear", "n_intervals"),
    prevent_initial_call=True
)
def clear_log_flash(_):
    # Disable the interval until the next append and clear the text
    return "", True

# ---- ONE combined callback: init badge OR train + refresh badge ----
@app.callback(
    Output("flash", "children", allow_duplicate=True),
    Output("model-badge", "children"),
    Output("model-badge", "className"),
    Input("init-tick", "n_intervals"),   # fires once on page load
    Input("train-model", "n_clicks"),    # fires on button click
    prevent_initial_call="initial_duplicate"
)
def init_or_train(init_tick, train_click):
    trig = ctx.triggered_id
    msg = dash.no_update
    if trig == "train-model":
        os.makedirs(MODEL_DIR, exist_ok=True)
        try:
            proc = subprocess.run(["python", "ml/train_tps.py"], capture_output=True, text=True, check=False)
            if proc.returncode == 0:
                last = (proc.stdout.splitlines()[-1] if proc.stdout else "OK")
                msg = f"Model trained. {last}"
            else:
                msg = "Training failed. " + (proc.stderr.splitlines()[-1] if proc.stderr else "See console")
        except Exception as e:
            msg = f"Training error: {e}"
    label, klass = _read_model_status()
    return msg, label, klass

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)


























