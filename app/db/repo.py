from __future__ import annotations
from typing import List, Tuple, Optional
import numpy as np
from datetime import datetime
from sqlalchemy import select, desc
from sqlalchemy.orm import Session
from .models import Employee, EmployeeTemplate, AttendanceEvent

def upsert_employee(session: Session, name: str) -> Employee:
    emp = session.execute(select(Employee).where(Employee.name == name)).scalar_one_or_none()
    if emp is None:
        emp = Employee(name=name)
        session.add(emp)
        session.commit()
        session.refresh(emp)
    return emp

def upsert_template(session: Session, employee_id: int, angle: str, emb: np.ndarray) -> None:
    emb = emb.astype(np.float32)
    blob = emb.tobytes()
    dim = int(emb.size)

    tpl = session.execute(
        select(EmployeeTemplate).where(EmployeeTemplate.employee_id == employee_id, EmployeeTemplate.angle == angle)
    ).scalar_one_or_none()

    if tpl is None:
        tpl = EmployeeTemplate(employee_id=employee_id, angle=angle, dim=dim, emb=blob, updated_at=datetime.utcnow())
        session.add(tpl)
    else:
        tpl.dim = dim
        tpl.emb = blob
        tpl.updated_at = datetime.utcnow()
    session.commit()

def load_gallery(session: Session) -> Tuple[List[int], List[str], List[str], np.ndarray]:
    rows = session.execute(
        select(Employee.id, Employee.name, EmployeeTemplate.angle, EmployeeTemplate.emb, EmployeeTemplate.dim)
        .join(EmployeeTemplate, EmployeeTemplate.employee_id == Employee.id)
        .order_by(Employee.id)
    ).all()

    emp_ids: List[int] = []
    names: List[str] = []
    angles: List[str] = []
    embs = []

    for emp_id, name, angle, blob, dim in rows:
        vec = np.frombuffer(blob, dtype=np.float32, count=int(dim))
        emp_ids.append(int(emp_id))
        names.append(str(name))
        angles.append(str(angle))
        embs.append(vec)

    if not embs:
        return emp_ids, names, angles, np.zeros((0, 0), dtype=np.float32)

    mat = np.vstack(embs).astype(np.float32)
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
    return emp_ids, names, angles, mat

def insert_attendance(session: Session, employee_id: int, name: str, camera_id: str, ts: str, similarity: float, snapshot_path: Optional[str]) -> None:
    ev = AttendanceEvent(
        employee_id=employee_id, name=name, camera_id=camera_id, ts=ts,
        similarity=float(similarity), snapshot_path=snapshot_path
    )
    session.add(ev)
    session.commit()

def list_employees(session: Session):
    return session.execute(select(Employee).order_by(Employee.id)).scalars().all()

def list_attendance(session: Session, limit: int = 200):
    return session.execute(select(AttendanceEvent).order_by(desc(AttendanceEvent.id)).limit(limit)).scalars().all()
