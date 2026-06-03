import httpx
import deepl
import os
from dotenv import load_dotenv
from fastapi import HTTPException

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
DEEPL_API_KEY = os.getenv("DEEPL_API_KEY")

# Cost per 1M characters (production pricing)
CLAUDE_COST_PER_1M_INPUT_TOKENS = 3.00   # claude-haiku-3-5 input
CLAUDE_COST_PER_1M_OUTPUT_TOKENS = 15.00  # claude-haiku-3-5 output
DEEPL_COST_PER_1M_CHARS = 25.00           # DeepL API Pro

# Rough token estimate: 1 token ≈ 4 characters
def estimate_claude_cost(input_chars: int, output_chars: int) -> float:
    input_tokens = input_chars / 4
    output_tokens = output_chars / 4
    return (
        (input_tokens / 1_000_000) * CLAUDE_COST_PER_1M_INPUT_TOKENS +
        (output_tokens / 1_000_000) * CLAUDE_COST_PER_1M_OUTPUT_TOKENS
    )

def estimate_deepl_cost(chars: int) -> float:
    return (chars / 1_000_000) * DEEPL_COST_PER_1M_CHARS


TRANSLATION_PROMPT = """You are a professional Arabic translator specializing in location data for a global chauffeur booking platform.

Translate the following text from {src_lang} to {tgt_lang}.

Follow these rules strictly:

1. Street names: Transliterate the full street name into Arabic script AND translate the street type.
   Examples:
   - "Cranberry Highway" → "طريق كرانبيري السريع"
   - "Edgware Road" → "طريق إدجوير"
   - "Piccadilly" → "بيكاديلي"
   - "Fifth Avenue" → "الجادة الخامسة"
   - "Jumeirah Beach Road" → "طريق شاطئ الجميرا"

2. Street type translations (always translate these):
   - Highway / Freeway → طريق سريع
   - Road → طريق
   - Street → شارع
   - Avenue → جادة
   - Boulevard → شارع رئيسي
   - Lane → ممر
   - Drive → طريق

3. City and country names: Always use the standard Arabic name.
   Examples:
   - London → لندن
   - Dubai → دبي
   - Massachusetts → ماساتشوستس
   - Wareham → ويرهام
   - United Kingdom → المملكة المتحدة
   - United Arab Emirates → الإمارات العربية المتحدة
   - United States → الولايات المتحدة

4. Hotel and venue names: Use the official Arabic name if well-known, otherwise transliterate fully.
   Examples:
   - Hilton → هيلتون
   - Ritz Carlton → ريتز كارلتون
   - Four Seasons → فور سيزونز

5. Numbers, postal codes, unit numbers: Keep exactly as-is. Never translate digits.

6. Punctuation: Keep commas and structure identical to the input.

7. CRITICAL: Never leave any English words untranslated or un-transliterated. Every word must appear in Arabic script in the output.

Return ONLY the translated text — no explanation, no quotes, no preamble.

Text:
{text}"""


async def translate_claude(text: str, src_lang: str, tgt_lang: str) -> dict:
    prompt = TRANSLATION_PROMPT.format(src_lang=src_lang, tgt_lang=tgt_lang, text=text)

    async with httpx.AsyncClient(timeout=30) as client:
        try:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-haiku-4-5",
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            response.raise_for_status()
            data = response.json()
            translated = data["content"][0]["text"].strip()

            # Real token usage from API response
            input_tokens = data["usage"]["input_tokens"]
            output_tokens = data["usage"]["output_tokens"]
            cost = (
                (input_tokens / 1_000_000) * CLAUDE_COST_PER_1M_INPUT_TOKENS +
                (output_tokens / 1_000_000) * CLAUDE_COST_PER_1M_OUTPUT_TOKENS
            )

            return {
                "translated": translated,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "chars_billed": input_tokens * 4,
                "cost_usd": round(cost, 8),
                "cost_per_1m": f"$3.00 input / $15.00 output per 1M tokens",
            }
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                raise HTTPException(status_code=429, detail="Claude rate limit. Try again shortly.")
            elif e.response.status_code == 401:
                raise HTTPException(status_code=401, detail="Invalid Anthropic API key.")
            raise HTTPException(status_code=500, detail=f"Claude error: {e.response.status_code}")


async def translate_deepl(text: str, src_lang: str, tgt_lang: str) -> dict:
    src_code = "EN" if src_lang == "English" else "AR"
    tgt_code = "AR" if tgt_lang == "Arabic" else "EN-US"

    try:
        import asyncio
        loop = asyncio.get_event_loop()

        def _do_translate():
            translator = deepl.Translator(DEEPL_API_KEY)
            return translator.translate_text(
                text,
                source_lang=src_code,
                target_lang=tgt_code,
            )

        result = await loop.run_in_executor(None, _do_translate)
        translated = result.text
        chars_billed = len(text)
        cost = estimate_deepl_cost(chars_billed)

        return {
            "translated": translated,
            "input_tokens": None,
            "output_tokens": None,
            "chars_billed": chars_billed,
            "cost_usd": round(cost, 8),
            "cost_per_1m": "$25.00 per 1M characters",
        }
    except deepl.AuthorizationException:
        raise HTTPException(status_code=401, detail="Invalid DeepL API key.")
    except deepl.QuotaExceededException:
        raise HTTPException(status_code=429, detail="DeepL quota exceeded.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DeepL error: {str(e)}")


async def translate(text: str, src_lang: str, tgt_lang: str, provider: str) -> dict:
    if provider == "claude":
        return await translate_claude(text, src_lang, tgt_lang)
    elif provider == "deepl":
        return await translate_deepl(text, src_lang, tgt_lang)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider}")