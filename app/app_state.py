from __future__ import annotations
from dataclasses import dataclass
from sqlalchemy.orm import Session
from .config import AppConfig
from .db.database import make_engine, make_session_factory
from .db.models import Base

@dataclass
class AppState:
    cfg: AppConfig
    engine: object
    SessionLocal: object

def init_state(cfg: AppConfig) -> AppState:
    engine = make_engine(cfg.db.url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = make_session_factory(engine)
    return AppState(cfg=cfg, engine=engine, SessionLocal=SessionLocal)

def get_session(state: AppState) -> Session:
    return state.SessionLocal()
