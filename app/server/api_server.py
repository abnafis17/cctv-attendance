from __future__ import annotations
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Optional

from ..config import load_config
from ..app_state import init_state, get_session
from ..db import repo

class EmployeeOut(BaseModel):
    id: int
    name: str

class AttendanceOut(BaseModel):
    id: int
    employee_id: int
    name: str
    camera_id: str
    ts: str
    similarity: float
    snapshot_path: Optional[str] = None

def create_app() -> FastAPI:
    cfg = load_config()
    state = init_state(cfg)

    app = FastAPI(title="CCTV Attendance API", version="2.0.0")
    templates = Jinja2Templates(directory="app/server/templates")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    # ---- Dashboard (HTML) ----
    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request):
        session = get_session(state)
        employees = repo.list_employees(session)
        events = repo.list_attendance(session, limit=50)
        return templates.TemplateResponse(
            "dashboard.html",
            {"request": request, "employees": employees, "events": events}
        )

    @app.get("/employees_page", response_class=HTMLResponse)
    def employees_page(request: Request):
        session = get_session(state)
        employees = repo.list_employees(session)
        return templates.TemplateResponse("employees.html", {"request": request, "employees": employees})

    @app.get("/attendance_page", response_class=HTMLResponse)
    def attendance_page(request: Request, limit: int = Query(200, ge=1, le=2000)):
        session = get_session(state)
        events = repo.list_attendance(session, limit=limit)
        return templates.TemplateResponse("attendance.html", {"request": request, "events": events, "limit": limit})

    # ---- API (JSON) ----
    @app.get("/employees", response_model=List[EmployeeOut])
    def employees():
        session = get_session(state)
        rows = repo.list_employees(session)
        return [EmployeeOut(id=e.id, name=e.name) for e in rows]

    @app.get("/attendance", response_model=List[AttendanceOut])
    def attendance(limit: int = Query(200, ge=1, le=2000)):
        session = get_session(state)
        rows = repo.list_attendance(session, limit=limit)
        return [
            AttendanceOut(
                id=r.id, employee_id=r.employee_id, name=r.name, camera_id=r.camera_id,
                ts=r.ts, similarity=r.similarity, snapshot_path=r.snapshot_path
            ) for r in rows
        ]

    return app

app = create_app()

if __name__ == "__main__":
    import uvicorn
    cfg = load_config()
    uvicorn.run("app.server.api_server:app", host=cfg.server.host, port=int(cfg.server.port), reload=False)
