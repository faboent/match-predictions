"""Tiny web server: serves the site and the prediction JSON."""
from __future__ import annotations

import json
import os
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from data import ROOT

app = FastAPI(title="Match Predictions")
FRONT = ROOT / "frontend"
lock = threading.Lock()


def _load(name: str):
    p = ROOT / "data" / f"{name}.json"
    if not p.exists():
        raise HTTPException(404, f"No {name} predictions yet")
    return json.loads(p.read_text())


@app.get("/api/football")
def football():
    return _load("predictions")


@app.get("/api/basketball")
def basketball():
    return _load("basketball")


@app.post("/api/refresh/{sport}")
def refresh(sport: str):
    if sport not in ("football", "basketball"):
        raise HTTPException(404, "unknown sport")
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "A refresh is already running")
    try:
        if sport == "football":
            import predict
            predict.run()
        else:
            import nba
            nba.run()
    finally:
        lock.release()
    return {"ok": True}


AUTO_HOURS = float(os.environ.get("AUTO_UPDATE_HOURS", "3"))


def _auto_update():
    """Refresh both sports every few hours so finished matches get marked won/lost without anyone pressing Refresh."""
    while True:
        time.sleep(AUTO_HOURS * 3600)
        with lock:
            for name in ("predict", "nba"):
                try:
                    __import__(name).run()
                except Exception as e:  # keep the loop alive; the next cycle will retry
                    print(f"[auto-update] {name} failed: {e}", flush=True)


@app.on_event("startup")
def _start_auto_update():
    if AUTO_HOURS > 0:
        threading.Thread(target=_auto_update, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(FRONT / "index.html")
