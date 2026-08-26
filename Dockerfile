FROM python:3.11.9-slim-bookworm

# Install GDAL / geospatial runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgdal-dev \
        g++ \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt

COPY solution   ./solution
COPY schemas    ./schemas
COPY validate_predictions.py README.md ./

ENTRYPOINT ["python", "-m", "solution.infer"]
CMD ["--help"]
