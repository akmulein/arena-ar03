FROM python:3.13-slim-bookworm@sha256:a5a7017efc5969e00ae2b91c8eb0631049a569652aa4ffc4501769049ae45c72
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/arena
WORKDIR /opt/arena
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv==0.8.13 && uv sync --frozen --no-dev --no-install-project \
    && useradd --uid 10001 --create-home arena \
    && apt-get update && apt-get install -y --no-install-recommends git curl ripgrep ca-certificates iptables squid \
    && rm -rf /var/lib/apt/lists/*
COPY evaluator ./evaluator
COPY common ./common
COPY prompts ./prompts
COPY AGENTS.md ./
COPY prompts/start.md ./README.md
COPY cases/ar-03/deploy/network-guard.sh cases/ar-03/deploy/squid.conf /opt/network/
COPY cases/ar-03/deploy/relay.py /opt/network/relay.py
USER 10001:10001
WORKDIR /workspace
CMD ["sleep", "infinity"]
