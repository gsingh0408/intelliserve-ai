import logging, time
from intelliserve import classifier, rag
from api.app import app

log = logging.getLogger("intelliserve.serve")
t0 = time.time()
classifier.load_model()      # TF-IDF model
rag._resources()             # vector DB + embedder + reranker (the 38-second part)
log.info("Warm-up finished in %.1f s", time.time() - t0)
logging.getLogger("werkzeug").setLevel(logging.WARNING)
app.run(host="127.0.0.1", port=5000, threaded=True)
