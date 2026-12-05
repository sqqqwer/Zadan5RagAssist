FROM python:3.12-slim-bookworm

ARG TORCH_VARIANT=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EMBEDDING_MODEL=models/multilingual-e5-small \
    EMBEDDING_BASE_MODEL=models/multilingual-e5-base \
    RERANKER_MODEL=models/bge-reranker-v2-m3

WORKDIR /app

COPY pyproject.toml poetry.lock ./

RUN python - <<'PY'
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

with open("pyproject.toml", "rb") as file:
    dependencies = tomllib.load(file)["project"]["dependencies"]
with open("poetry.lock", "rb") as file:
    packages = tomllib.load(file)["package"]

versions = {}
for package in packages:
    if "main" in package["groups"]:
        versions.setdefault(package["name"], set()).add(package["version"])

torch_version = versions.pop("torch").pop().split("+", 1)[0]
torch_variant = os.environ["TORCH_VARIANT"]
pip = [sys.executable, "-m", "pip", "install", "--no-cache-dir"]
subprocess.run([
    *pip, "--index-url", f"https://download.pytorch.org/whl/{torch_variant}",
    f"torch=={torch_version}+{torch_variant}",
], check=True)

constraints = Path("/tmp/requirements-constraints.txt")
constraints.write_text("\n".join(
    f"{name}=={next(iter(locked))}" for name, locked in versions.items() if len(locked) == 1
), encoding="utf-8")

requirements = [item for item in dependencies if not re.match(r"^torch\b", item)]
subprocess.run([*pip, "--constraint", str(constraints), *requirements], check=True)
constraints.unlink()
PY

RUN groupadd -g 10001 appuser \
    && useradd -m -u 10001 -g appuser appuser \
    && mkdir -p /app/models /app/data/chroma /app/logs \
    && chown appuser:appuser /app/models /app/data/chroma /app/logs

USER appuser

RUN python - <<'PY'
import os
from tempfile import TemporaryDirectory

from sentence_transformers import SentenceTransformer

with TemporaryDirectory() as cache_dir:
    model = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu", cache_folder=cache_dir)
    model.save_pretrained(os.environ["EMBEDDING_MODEL"])
PY

RUN python - <<'PY'
import os
from tempfile import TemporaryDirectory

from sentence_transformers import CrossEncoder

with TemporaryDirectory() as cache_dir:
    model = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu", cache_folder=cache_dir)
    model.save_pretrained(os.environ["RERANKER_MODEL"])
PY

RUN python - <<'PY'
import os
from tempfile import TemporaryDirectory

from sentence_transformers import SentenceTransformer

with TemporaryDirectory() as cache_dir:
    model = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu", cache_folder=cache_dir)
    model.save_pretrained(os.environ["EMBEDDING_BASE_MODEL"])
PY

COPY app ./app
COPY eval ./eval
COPY scripts ./scripts
COPY data/promts ./data/promts
COPY data/raw ./data/raw

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c \
  "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/healthz')"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
