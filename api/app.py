import logging, time
from flask import Flask, g, jsonify, request
from pydantic import BaseModel, Field, ValidationError
from werkzeug.exceptions import HTTPException
from intelliserve import classifier, config, extraction, rag

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("intelliserve.api")

class TextIn(BaseModel):
    text: str = Field(min_length=3, max_length=config.MAX_TEXT_CHARS)

class QuestionIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)

def create_app():
    app = Flask(__name__)

    @app.before_request
    def start_and_authenticate():
        g.start = time.time()
        if request.path != "/health" and config.API_KEY and request.headers.get("X-API-Key") != config.API_KEY:
            return jsonify(error="unauthorized: missing or wrong X-API-Key header"), 401

    @app.after_request
    def log_and_time(response):
        ms = (time.time() - g.get("start", time.time())) * 1000
        response.headers["X-Response-Time-ms"] = f"{ms:.0f}"
        log.info("%s %s -> %s in %.0f ms", request.method, request.path, response.status_code, ms)
        return response

    @app.errorhandler(ValidationError)
    def invalid_input(e):
        return jsonify(error="invalid input", details=e.errors(include_url=False, include_context=False, include_input=False)), 422

    @app.errorhandler(Exception)
    def unexpected(e):
        if isinstance(e, HTTPException):
            return jsonify(error=e.description), e.code
        log.exception("Unhandled error")
        return jsonify(error="internal error - please retry"), 500

    def body(model):
        return model.model_validate(request.get_json(silent=True) or {})

    @app.get("/health")
    def health():
        return jsonify(status="ok", llm_model=config.GEMINI_MODEL)

    @app.post("/v1/classify")
    def classify():
        return jsonify(classifier.classify(body(TextIn).text))

    @app.post("/v1/analyze")
    def analyze():
        text = body(TextIn).text
        return jsonify(classifier=classifier.classify(text), llm=extraction.extract(text))

    @app.post("/v1/reply")
    def reply():
        return jsonify(rag.draft_reply(body(TextIn).text))

    @app.post("/v1/policy/ask")
    def policy_ask():
        return jsonify(rag.answer(body(QuestionIn).question))

    return app

app = create_app()
