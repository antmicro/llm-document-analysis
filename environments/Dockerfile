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
    gnupg2 curl ca-certificates && \
    curl -fsSLO https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && \
    rm -rf /var/lib/apt/lists/*

ARG CUDA_VER="12-6"
ARG CUDNN_VER="9.7.0.66-1"
# Must match the llama-cpp-python version pinned in pyproject.toml
ARG LLAMA_CPP_VERSION="0.3.20"

RUN apt-get update && $INST \
    cuda-command-line-tools-${CUDA_VER} \
    cuda-compat-${CUDA_VER} \
    cuda-compiler-${CUDA_VER} \
    cuda-libraries-${CUDA_VER} \
    cuda-libraries-dev-${CUDA_VER} \
    cuda-minimal-build-${CUDA_VER} \
    cuda-nsight-compute-${CUDA_VER} \
    cuda-nvcc-${CUDA_VER} \
    cuda-nvml-dev-${CUDA_VER} \
    cuda-nvrtc-dev-${CUDA_VER} \
    cuda-toolkit-${CUDA_VER}-config-common \
    libcublas-dev-${CUDA_VER} \
    libcudnn9-cuda-12=${CUDNN_VER} \
    libcudnn9-dev-cuda-12=${CUDNN_VER} \
    ca-certificates \
    curl \
    gnupg2 \
    make \
    python3 \
    python3-dev \
    python3-pip \
    python3-setuptools \
    python3-venv \
    git \
    build-essential \
    g++-x86-64-linux-gnu \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

RUN rm /usr/lib/python3.11/EXTERNALLY-MANAGED
RUN $PIPINST -U pip uv

# Force portable llama-cpp-python build.
# Avoids illegal CPU instructions.
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF -DGGML_CUDA=ON"
ENV CUDACXX=/usr/local/cuda/bin/nvcc
RUN $PIPINST --no-binary=llama-cpp-python "llama-cpp-python==${LLAMA_CPP_VERSION}"

# Install dependencies in a cache-friendly manner.
# Cache is updated only when pyproject.toml changes.
RUN mkdir /kenning-llm-document-analysis
COPY ./pyproject.toml /kenning-llm-document-analysis/
RUN $UVINST \
    "/kenning-llm-document-analysis[llm,website,test,layoutanalyzer,docs,lightrag]"

RUN $PIPINST --no-build-isolation \
    'git+https://github.com/facebookresearch/detectron2.git'

RUN $UVINST "opencv-python-headless==4.11.*"

# Install the project without dependencies.
COPY . /kenning-llm-document-analysis
COPY --from=frontend /build/llm_document_analysis/website/frontend/ \
    /kenning-llm-document-analysis/llm_document_analysis/website/frontend/
RUN $UVINST --no-deps "/kenning-llm-document-analysis"
RUN rm -rf /kenning-llm-document-analysis

COPY version.txt /version.txt

ENTRYPOINT ["llm-analysis"]
