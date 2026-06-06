import asyncio
import json
import httpx
import os
import time
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
DEEPL_API_KEY     = os.getenv("DEEPL_API_KEY")

INPUT_FILE  = "demo_data.json"
OUTPUT_FILE = "batch_results.json"

MAX_RETRIES  = 3
RETRY_DELAY  = 10.0  # seconds to wait after a 429
RECORD_GAP   = 2.0   # seconds between records — respects Claude RPM limit

TRANSLATION_PROMPT = """You are a professional Arabic translator specializing in location data.

Translate BOTH fields below from English to Arabic.

Rules:
1. Transliterate ALL English words into Arabic script — never leave English untranslated
2. Street types: Highway→طريق سريع, Road→طريق, Street→شارع, Avenue→جادة, Lane→ممر
3. City/country names: use standard Arabic (London→لندن, India→الهند, United States→الولايات المتحدة)
4. Hotel/venue names: transliterate fully into Arabic script
5. Numbers and postcodes: keep exactly as-is
6. Return ONLY this exact format, nothing else:

NAME: <translated name>
ADDRESS: <translated address>

Fields to translate:
NAME: {name}
ADDRESS: {address}"""


def parse_claude_response(text: str) -> tuple[str, str]:
    name, address = "", ""
    for line in text.strip().splitlines():
        if line.startswith("NAME:"):
            name = line[5:].strip()
        elif line.startswith("ADDRESS:"):
            address = line[8:].strip()
    return name, address


async def translate_claude(client: httpx.AsyncClient, name: str, address: str) -> tuple[str, str]:
    prompt = TRANSLATION_PROMPT.format(name=name, address=address)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            res = await client.post(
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
                timeout=30,
            )

            # Handle 429 explicitly with longer wait
            if res.status_code == 429:
                wait = RETRY_DELAY * attempt
                print(f"    [Claude] 429 rate limit — waiting {wait}s (attempt {attempt}/{MAX_RETRIES})")
                await asyncio.sleep(wait)
                continue

            res.raise_for_status()
            data = res.json()
            text = data["content"][0]["text"].strip()
            return parse_claude_response(text)

        except httpx.HTTPStatusError as e:
            if attempt == MAX_RETRIES:
                return f"ERROR: HTTP {e.response.status_code}", f"ERROR: HTTP {e.response.status_code}"
            await asyncio.sleep(RETRY_DELAY * attempt)

        except Exception as e:
            if attempt == MAX_RETRIES:
                return f"ERROR: {str(e)}", f"ERROR: {str(e)}"
            await asyncio.sleep(RETRY_DELAY * attempt)

    return "ERROR: max retries exceeded", "ERROR: max retries exceeded"


async def translate_deepl(name: str, address: str) -> tuple[str, str]:
    import deepl as deepl_lib

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            loop = asyncio.get_event_loop()
            def _call():
                t = deepl_lib.Translator(DEEPL_API_KEY)
                r1 = t.translate_text(name,    source_lang="EN", target_lang="AR").text
                r2 = t.translate_text(address, source_lang="EN", target_lang="AR").text
                return r1, r2
            return await loop.run_in_executor(None, _call)

        except Exception as e:
            if attempt == MAX_RETRIES:
                return f"ERROR: {str(e)}", f"ERROR: {str(e)}"
            await asyncio.sleep(RETRY_DELAY * attempt)

    return "ERROR: max retries exceeded", "ERROR: max retries exceeded"


async def process_record(
    client: httpx.AsyncClient,
    record: dict,
    index: int,
    total: int,
) -> dict:
    name    = record.get("placenameEN", "") or ""
    address = record.get("address", "")    or ""

    print(f"[{index+1}/{total}] {name[:65]}")

    # Claude = 1 call for both fields
    # DeepL  = run concurrently with Claude
    (claude_result, deepl_result) = await asyncio.gather(
        translate_claude(client, name, address),
        translate_deepl(name, address),
    )

    name_claude, addr_claude = claude_result
    name_deepl,  addr_deepl  = deepl_result

    status_claude = "error" if any(
        str(v).startswith("ERROR") for v in [name_claude, addr_claude]
    ) else "ok"

    status_deepl = "error" if any(
        str(v).startswith("ERROR") for v in [name_deepl, addr_deepl]
    ) else "ok"

    print(f"  Claude: {'ok' if status_claude == 'ok' else 'FAIL'}  "
          f"DeepL: {'ok' if status_deepl == 'ok' else 'FAIL'}")

    return {
        "index":      index,
        "placeId":    record.get("placeId", ""),
        "type":       record.get("type", ""),
        "lat":        record.get("lat"),
        "lng":        record.get("lng"),
        "placenameEN": name,
        "addressEN":   address,
        "claude": {
            "placenameAR": name_claude,
            "addressAR":   addr_claude,
            "status":      status_claude,
        },
        "deepl": {
            "placenameAR": name_deepl,
            "addressAR":   addr_deepl,
            "status":      status_deepl,
        },
    }


async def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)

    total = len(records)
    print(f"Starting batch: {total} records")
    print(f"Retries: {MAX_RETRIES} | Record gap: {RECORD_GAP}s")
    print(f"Estimated time: ~{round(total * RECORD_GAP / 60, 1)} min minimum\n")

    results = []
    start   = time.time()
    failed_claude = 0
    failed_deepl  = 0

    async with httpx.AsyncClient() as client:
        for i, record in enumerate(records):
            result = await process_record(client, record, i, total)
            results.append(result)

            if result["claude"]["status"] != "ok": failed_claude += 1
            if result["deepl"]["status"]  != "ok": failed_deepl  += 1

            # Progress every 10 records
            if (i + 1) % 10 == 0:
                elapsed = time.time() - start
                rate    = (i + 1) / elapsed
                eta     = (total - i - 1) / rate
                print(f"\n--- Progress: {i+1}/{total} | "
                      f"Elapsed: {elapsed:.0f}s | "
                      f"ETA: {eta:.0f}s ---\n")

            if i < total - 1:
                await asyncio.sleep(RECORD_GAP)

    elapsed   = time.time() - start
    ok_claude = total - failed_claude
    ok_deepl  = total - failed_deepl

    print(f"\n{'='*50}")
    print(f"Done in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Claude: {ok_claude}/{total} ok  ({failed_claude} failed)")
    print(f"DeepL:  {ok_deepl}/{total} ok  ({failed_deepl} failed)")
    print(f"{'='*50}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "meta": {
                "total":       total,
                "elapsed_s":   round(elapsed, 1),
                "ok_claude":   ok_claude,
                "ok_deepl":    ok_deepl,
                "fail_claude": failed_claude,
                "fail_deepl":  failed_deepl,
                "generated":   time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            "records": results,
        }, f, ensure_ascii=False, indent=2)

    print(f"Saved → {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())