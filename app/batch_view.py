from fastapi import APIRouter
from fastapi.responses import HTMLResponse, JSONResponse
from pathlib import Path
import json

router = APIRouter()

@router.get("/batch", response_class=HTMLResponse)
async def batch_view():
    return HTMLResponse(content=Path("app/templates/batch.html").read_text())

@router.get("/api/batch-results")
async def batch_results():
    p = Path("batch_results.json")
    if not p.exists():
        return JSONResponse({"error": "batch_results.json not found. Run: python run_batch.py"}, status_code=404)
    with open(p, encoding="utf-8") as f:
        return JSONResponse(json.load(f))