# Reproducible image: base pinned by digest, every Python dependency pinned by
# version AND sha256 hash (pip --require-hashes refuses anything else).
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HOME=/tmp

WORKDIR /app
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml ./
COPY config ./config
COPY realdata ./realdata
COPY src ./src
COPY tests ./tests

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app \
 && mkdir -p /app/out && chown -R app /app && chmod 0777 /app/out
USER app

EXPOSE 8080
ENTRYPOINT ["python", "-m", "voiceguard"]
# default: full end-to-end evaluation (generate -> audit -> benchmark -> report)
CMD ["demo", "--out", "/app/out"]
