FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    asciinema bash build-essential ca-certificates curl git libgomp1 pkg-config procps tmux \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash agent \
    && chown agent:agent /app
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && python -m pip check \
    && python -c "import fpylll, mpmath, networkx, numpy, openai, scipy, sympy; from google import genai"
