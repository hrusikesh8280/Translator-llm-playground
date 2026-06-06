from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pathlib import Path
from app.translator import translate as do_translate
from app.batch_view import router as batch_router  # ← import

app = FastAPI(title="Location Translator")         # ← only ONE app
app.include_router(batch_router)                   # ← register AFTER app is created


class TranslateRequest(BaseModel):
    text: str
    src_lang: str = "English"
    tgt_lang: str = "Arabic"
    provider: str = "claude"


class TranslateResponse(BaseModel):
    original: str
    translated: str
    provider: str
    chars_billed: int
    cost_usd: float
    cost_per_1m: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@app.get("/", response_class=HTMLResponse)
async def playground():
    return HTMLResponse(content=Path("app/templates/index.html").read_text())


@app.post("/translate", response_model=TranslateResponse)
async def translate(body: TranslateRequest):
    result = await do_translate(body.text, body.src_lang, body.tgt_lang, body.provider)
    return TranslateResponse(
        original=body.text,
        translated=result["translated"],
        provider=body.provider,
        chars_billed=result["chars_billed"],
        cost_usd=result["cost_usd"],
        cost_per_1m=result["cost_per_1m"],
        input_tokens=result.get("input_tokens"),
        output_tokens=result.get("output_tokens"),
    )


@app.get("/health")
async def health():
    return {"status": "ok"}