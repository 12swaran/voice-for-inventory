"""The Zenvo website and its offline API.

    python FULL_CODE/api/main.py        ->  http://127.0.0.1:8600   (only this computer can reach it)

Opening that address in a browser shows the dashboard (the React app built into FULL_CODE/web/dist). The same server
answers the weekly results as JSON (/weeks, /briefs, /flags, /incidents, /classify) and the dashboard's own /api/...
requests. Nothing here retrains the model. Cloud AI and outbound messaging are optional. See .env.example.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

FULL_CODE = Path(__file__).resolve().parents[1]
if str(FULL_CODE) not in sys.path:
    sys.path.insert(0, str(FULL_CODE))

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from voice import dashboard_data as dd
from voice.backend import SEVERITY, summary
from voice.escalation import (
    CHAIN_WIDE,
    brief_scope,
    escalation_rule,
    is_escalated,
    precision_statement,
)
from voice.lab import CHANNELS, classify_table
from voice.reports import prepare_region_brief
from vos_classifier import load_engine

MODEL_DATA = FULL_CODE / "trained_models" / "components"      # optional exports from train_final.py
WEB = FULL_CODE / "web" / "dist"                                # local build from the React source
log = logging.getLogger("vos.api")


def _dataset() -> tuple[Path, str]:
    """Keep each request on one dataset revision, including after an in-place rebuild."""
    art = dd.active_artifacts_dir()
    return art, dd.cache_token(art)


def _read(art: Path, name: str, **kw) -> pd.DataFrame:
    path = art / name
    if not path.is_file():
        raise HTTPException(503, f"{name} is missing. Run: python FULL_CODE/build.py --data data --no-submission")
    return pd.read_csv(path, **kw)


@lru_cache(maxsize=1)
def _master(art: Path, revision: str) -> pd.DataFrame:
    m = _read(art, "feedback_enriched.csv", parse_dates=["created_at", "week_start"], low_memory=False)
    return m.assign(scope=brief_scope(m), week=m["week_start"].dt.strftime("%Y-%m-%d"))


@lru_cache(maxsize=1)
def _flags(art: Path, revision: str) -> pd.DataFrame:
    return _read(art, "alerts_detailed.csv")


@lru_cache(maxsize=1)
def _incidents(art: Path, revision: str) -> pd.DataFrame:
    return _read(art, "incidents.csv", parse_dates=["first_seen", "last_seen"])


def _json(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


@lru_cache(maxsize=256)
def _brief(week: str, scope: str, art: Path, revision: str) -> dict:
    m = _master(art, revision)
    if week not in set(m["week"]):
        raise HTTPException(404, f"No data for week {week}. See /weeks.")
    if scope not in set(m["scope"]) | {CHAIN_WIDE}:
        raise HTTPException(404, f"Unknown scope {scope}. Use one of: {', '.join(sorted(set(m['scope'])))}.")
    return json.loads(json.dumps(prepare_region_brief(m, _flags(art, revision), week, scope, summary_fn=summary, severity_rank=SEVERITY), default=str))


@asynccontextmanager
async def _warm(app: FastAPI):
    load_engine()                     # model in memory before the first request
    art, revision = _dataset()
    if (art / "feedback_enriched.csv").is_file():
        _master(art, revision)
        _flags(art, revision)
        _incidents(art, revision)
    yield


app = FastAPI(title="Voice of Store", version="1.0", docs_url=None, redoc_url=None, lifespan=_warm)   # the docs pages load scripts from the internet


@app.middleware("http")
async def _timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    response.headers["X-Response-Time-Ms"] = f"{ms:.1f}"
    log.info("%s %s %s %.1f ms", request.method, request.url.path, response.status_code, ms)
    return response


from api import dashboard, dispatch, team_mail, workspace  # noqa: E402  (they import this package's siblings)

app.include_router(dashboard.router)
app.include_router(workspace.router)
app.include_router(team_mail.router)
app.include_router(dispatch.router)


def _page() -> FileResponse:
    if not (WEB / "index.html").is_file():
        raise HTTPException(503, "The dashboard is not built. Run: cd FULL_CODE/web && npm ci && npm run build")
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/", response_model=None)
def about(request: Request):
    if "text/html" in request.headers.get("accept", ""):
        return _page()                   # a browser: show the dashboard
    return {"name": "Voice of Store", "endpoints": ["/weeks", "/briefs/{week}/{scope}", "/incidents", "/flags", "POST /classify"],
            "escalation_rule": escalation_rule(), "precision": precision_statement()}


@app.get("/weeks")
def weeks() -> dict:
    m = _master(*_dataset())
    return {"weeks": sorted(m["week"].unique()), "scopes": sorted(m["scope"].unique())}


@app.get("/briefs/{week}/{scope}")
def brief(week: str, scope: str) -> dict:
    return _brief(week, scope, *_dataset())


@app.get("/flags")
def flags(week: str | None = None) -> list[dict]:
    f = _flags(*_dataset())
    return _json(f if week is None else f[f["as_of_week_start"].eq(week)])


@app.get("/incidents")
def incidents(store_id: str | None = None, issue_type_id: str | None = None, severity: str | None = None,
              from_day: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"), limit: int = Query(100, ge=1, le=1000)) -> dict:
    d = _incidents(*_dataset())
    for col, value in (("store_id", store_id), ("issue_type_id", issue_type_id), ("severity", severity)):
        if value is not None:
            d = d[d[col].eq(value)]
    if from_day is not None:
        try:
            d = d[d["first_seen"].ge(pd.Timestamp(from_day))]
        except ValueError as e:
            raise HTTPException(422, "from_day is not a valid date") from e
    return {"total": len(d), "incidents": _json(d.sort_values(["first_seen", "incident_id"]).head(limit))}


class Feedback(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)
    channel: Literal[CHANNELS] | None = None
    store_id: str | None = Field(None, max_length=40)
    rating: float | None = Field(None, ge=1, le=5)


PACK_DATA = FULL_CODE.parent / "data"                         # the official CSVs, where the README asks you to put them
_MODEL_FILES = (("asset_store_master.csv", "store_master.csv"), ("asset_taxonomy.csv", "issue_taxonomy.csv"),
                ("asset_week_calendar.csv", "week_calendar.csv"))


def _model_sources() -> list[Path] | None:
    """Where to read the store list, taxonomy and calendar: the copies train_final.py makes, else the data folder.

    The competition zip leaves trained_models/components/ out (it holds copies of the official data), so a fresh
    unzip reads them from data/ instead."""
    for folder, names in ((MODEL_DATA, [src for src, _ in _MODEL_FILES]), (PACK_DATA, [dst for _, dst in _MODEL_FILES])):
        paths = [folder / n for n in names]
        if all(p.is_file() for p in paths):
            return paths
    return None


@lru_cache(maxsize=1)
def _model_data() -> tempfile.TemporaryDirectory:
    """The store list, taxonomy and calendar under the file names the classifier expects."""
    sources = _model_sources()
    if sources is None:
        raise HTTPException(503, "The store list and taxonomy are missing. Put the official CSV files in the data/ folder "
                                 "next to FULL_CODE, as the README explains, then try again.")
    d = tempfile.TemporaryDirectory(prefix="vos_api_")        # kept by the cache, removed when the program ends
    for src, (_, dst) in zip(sources, _MODEL_FILES):
        shutil.copy(src, Path(d.name) / dst)
    return d


@app.post("/classify")
def classify(item: Feedback) -> dict:
    """Classify one new piece of feedback. Nothing is stored."""
    if not item.text.strip():
        raise HTTPException(422, "text is blank")
    ds = dd.active_dataset()
    source = PACK_DATA if ds["dataset_key"] == "original" else Path(ds["source_dir"])
    if not all((source / name).is_file() for _, name in _MODEL_FILES):
        if ds["dataset_key"] != "original" or source.is_dir():
            raise HTTPException(503, "The selected dataset is missing reference files. Reopen its data/ folder.")
        source = Path(_model_data().name)
    row = classify_table(pd.DataFrame([item.model_dump()]), source)
    r = json.loads(row.to_json(orient="records"))[0]
    keep = ("issue_type_id", "issue_type_name", "severity", "actionable", "owner_function", "store_id_inferred", "store_name", "region", "lang",
            "review_required", "review_reason", "recommended_action")
    return {**{k: r.get(k) for k in keep}, "escalate": bool(is_escalated(row).iloc[0])}


if (WEB / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/{page:path}", include_in_schema=False, response_model=None)
def spa(page: str, request: Request):
    """Dashboard pages such as /fix or /warnings are drawn by the React app; files in dist/ are served as they are."""
    if page.startswith("api/"):
        raise HTTPException(404, "Unknown address.")
    f = (WEB / page).resolve()
    if page and f.is_file() and WEB.resolve() in f.parents:
        return FileResponse(f)
    return _page()


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print("Zenvo is running. Open http://127.0.0.1:8600 in your browser. Press Ctrl+C to stop.")
    uvicorn.run(app, host="127.0.0.1", port=8600, access_log=False)
