import logging, os, random, time
from google import genai
from google.genai import errors, types
from . import config

log = logging.getLogger(__name__)
_client = None

def get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                               http_options=types.HttpOptions(timeout=30_000))
    return _client

def call_gemini(prompt, generation_config=None, retries=4):
    model = config.GEMINI_MODEL
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            text = get_client().models.generate_content(model=model, contents=prompt,
                                                        config=generation_config or {}).text.strip()
            log.info("Gemini %s: %.0f ms (attempt %d)", model, (time.time() - t0) * 1000, attempt)
            return text
        except errors.ServerError as e:
            log.warning("Gemini busy (%s) on %s, retry %d/%d", getattr(e, "code", "?"), model, attempt, retries)
            if attempt == 2:
                model = config.GEMINI_FALLBACK
            time.sleep(2 ** attempt + random.random())
        except errors.ClientError as e:
            if getattr(e, "code", None) == 429:
                log.warning("Rate limited, waiting 30s")
                time.sleep(30)
            else:
                raise
    raise RuntimeError("LLM unavailable after retries")
