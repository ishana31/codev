# Reproducible, sandboxed container image for running Codev inside GitHub Actions or locally
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_SYSTEM_PYTHON=1

# Install git, ripgrep (Tier 3 search fallback), curl, and Node.js (for JS/TS target repos)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ripgrep \
    ca-certificates \
    curl \
    nodejs \
    npm \
    && rm -rf /var/lib/apt/lists/*

# Install uv for deterministic fast installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /opt/codev
COPY pyproject.toml README.md ./
COPY src ./src

RUN uv pip install --system --no-cache .

# Create unprivileged user for local sandboxed runs
RUN useradd --create-home --shell /bin/bash codev && chown -R codev:codev /opt/codev
USER codev
WORKDIR /workspace

ENTRYPOINT ["codev"]
CMD ["--help"]
