FROM python:3.12-slim-bookworm
# Java is for Spark, libgomp for LightGBM, libexpat for reading satellite images
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps libgomp1 libexpat1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV LAKE=/lake PYTHONUNBUFFERED=1 DAGSTER_DISABLE_TELEMETRY=yes \
    GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR GDAL_HTTP_MAX_RETRY=4 GDAL_HTTP_RETRY_DELAY=2 CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif
CMD ["dagster", "job", "execute", "-m", "dams.pipeline", "-j", "weekly"]
