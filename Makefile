IMAGE ?= voiceguard:1.0.0
OUT   ?= $(CURDIR)/out

.PHONY: run build test serve hinglish local-run local-test lock clean

## One command: build the image and run the full evaluation (< 3 min).
## Results land in ./out (benchmark.json, holdout/report.html, ...).
run: build
	mkdir -p "$(OUT)"
	docker run --rm --user "$$(id -u):$$(id -g)" -v "$(OUT):/app/out" $(IMAGE)

build:
	docker build -t $(IMAGE) .

## Full automated test suite (unit, property-based, invariant, concurrency, API) in the container.
test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest

## Real-time API on http://localhost:8080 (docs at /docs).
serve: build
	docker run --rm -p 8080:8080 $(IMAGE) serve --port 8080 --db /tmp/voiceguard.db

## Opt-in: Hinglish (Hindi-English code-mixed) abuse evaluation. Downloads pinned data; never trains on it.
hinglish: build
	mkdir -p "$(OUT)"
	docker run --rm --user "$$(id -u):$$(id -g)" -v "$(OUT):/app/out" $(IMAGE) hinglish --out /app/out/hinglish

## Without Docker (Python 3.11+): pip install --require-hashes -r requirements.lock
local-run:
	PYTHONPATH=src python -m voiceguard demo --out out

local-test:
	python -m pytest

## Regenerate the hash-pinned lockfile inside the same base image as the Dockerfile.
lock:
	docker run --rm -v "$(CURDIR):/w" -w /w python:3.12.8-slim-bookworm sh -c \
	  "pip install -q pip-tools==7.4.1 && pip-compile -q --generate-hashes --allow-unsafe --strip-extras --no-emit-index-url -o requirements.lock requirements.in"

clean:
	rm -rf out .pytest_cache .hypothesis
