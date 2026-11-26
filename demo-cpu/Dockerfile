# syntax=docker/dockerfile:1

FROM node:22 AS frontend
WORKDIR /build
COPY llm-interface/package.json llm-interface/package-lock.json llm-interface/
RUN cd llm-interface && npm ci
COPY llm-interface/ llm-interface/
RUN cd llm-interface && npm run deploy

FROM debian:bookworm

ENV INST="env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends"
ENV PYTHON="python3"
ENV PIPINST="${PYTHON} -m pip install --no-cache-dir"
ENV UVINST="uv pip install --no-cache --system"

RUN apt-get update && $INST \
    python3 \
    python3-dev \
    python3-pip \
    python3-setuptools \
    python3-venv \
    git \
    build-essential \
    g++-x86-64-linux-gnu \
    libgl1 \
    libglib2.0-0

RUN rm /usr/lib/python3.11/EXTERNALLY-MANAGED
RUN $PIPINST -U pip uv

RUN mkdir /kenning-llm-document-analysis
COPY ./pyproject.toml /kenning-llm-document-analysis/
RUN $UVINST \
    "/kenning-llm-document-analysis[website]"

# Download models from HuggingFace
ENV HF_HOME=/opt/hf-cache
RUN python3 - <<'EOF'
import nltk
from huggingface_hub import snapshot_download

for repo in (
    "BAAI/bge-m3",
    "cross-encoder/ms-marco-MiniLM-L-12-v2",
):
    snapshot_download(repo)

for corpus in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(corpus, quiet=True)
EOF

# Install the project without dependencies.
COPY . /kenning-llm-document-analysis
COPY --from=frontend /build/llm_document_analysis/website/frontend/ \
    /kenning-llm-document-analysis/llm_document_analysis/website/frontend/
RUN $UVINST --no-deps "/kenning-llm-document-analysis"
RUN rm -rf /kenning-llm-document-analysis

ENTRYPOINT ["llm-analysis"]
