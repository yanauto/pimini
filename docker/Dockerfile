FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    jq \
    ripgrep \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /bin/sh pimini

WORKDIR /opt/pimini
COPY pyproject.toml ./
COPY pimini ./pimini
RUN pip install --no-cache-dir --no-deps .

USER pimini
WORKDIR /workspace
ENTRYPOINT ["pimini"]
