# Một image dùng chung cho spark-master, spark-worker và app (Python 3.11 + Java 17 + Spark 4.2.0).
FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps curl \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYSPARK_PYTHON=python \
    SPARK_CONF_DIR=/opt/spark-conf \
    PYTHONPATH=/opt/app

COPY requirement.txt /tmp/requirement.txt
# Thêm index của PyTorch để pip lấy torch bản CPU (2.15.0+cpu), nhẹ hơn nhiều so với bản CUDA trên PyPI.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirement.txt

COPY docker/spark-defaults.conf /opt/spark-conf/spark-defaults.conf
# Tải sẵn các jar trong spark.jars.packages vào ~/.ivy2 để lúc chạy không cần mạng.
RUN python -c "from pyspark.sql import SparkSession; SparkSession.builder.master('local[1]').getOrCreate().stop()"

WORKDIR /opt/app
CMD ["sleep", "infinity"]
