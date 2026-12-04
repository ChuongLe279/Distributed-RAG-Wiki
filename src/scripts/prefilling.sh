#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
export PYTHONIOENCODING=utf-8
# Leave CPU time for the local Spark driver during model inference.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"

cd "$(dirname "$0")/../.."

xml_path="data/raw/prefilling/wiki-small.xml"
if [[ ! -f "$xml_path" ]]; then
    echo "File not found: $xml_path" >&2
    exit 1
fi

if [[ -x .venv311/Scripts/python.exe ]]; then
    python_bin=.venv311/Scripts/python.exe
elif [[ -x .venv311/bin/python ]]; then
    python_bin=.venv311/bin/python
else
    python_bin=python
fi

exec "$python_bin" - "$xml_path" <<'PY'
import os
import sys

# Spark forwards worker logs as raw UTF-8 bytes to the driver's console.
if sys.platform == "win32":
    import atexit
    import ctypes

    console = ctypes.windll.kernel32
    previous_code_page = console.GetConsoleOutputCP()
    if previous_code_page and previous_code_page != 65001:
        if console.SetConsoleOutputCP(65001):
            atexit.register(console.SetConsoleOutputCP, previous_code_page)

from delta import configure_spark_with_delta_pip
from pyspark import SparkConf
from pyspark.sql import SparkSession

# Set native paths for both this driver and its local Spark Python workers.
src_dir = os.path.abspath("src")
sys.path.insert(0, src_dir)
existing_path = os.environ.get("PYTHONPATH")
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (src_dir, existing_path)))

from offline.prefilling.prefilling import PrefillPipeline

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
embedding_batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", "2"))
if embedding_batch_size < 1:
    raise ValueError("EMBEDDING_BATCH_SIZE must be positive")
# Each concurrent embedding worker loads its own copy of BGE-M3.
master = os.environ.get("SPARK_MASTER") or SparkConf().get("spark.master", "local[1]")
builder = (
    SparkSession.builder.appName("Wikipedia Prefilling")
    .master(master)
    .config("spark.executorEnv.PYTHONIOENCODING", os.environ["PYTHONIOENCODING"])
    .config("spark.sql.execution.arrow.maxRecordsPerBatch", str(min(32, embedding_batch_size)))
    # Windows Python workers retain this socket timeout while processing large wiki pages.
    .config("spark.python.authenticate.socketTimeout", "600s")
    .config("spark.python.worker.faulthandler.enabled", "true")
    .config("spark.sql.execution.pyspark.udf.faulthandler.enabled", "true")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
)
spark = configure_spark_with_delta_pip(builder).getOrCreate()
try:
    pipeline = PrefillPipeline.from_xml(
        xml_path=sys.argv[1],
        # Model và collection mặc định lấy từ src/embedding_config.py, dùng chung với streaming và online.
        embedding_batch_size=embedding_batch_size,
        vector_store=os.environ.get("MILVUS_URI", "http://localhost:19530"),
        delta_lake_path="data/processed/delta",
    )
    pipeline.run()
finally:
    spark.stop()
PY
