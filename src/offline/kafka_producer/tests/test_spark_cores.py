"""Unit test cho cách chia core: get_spark đặt spark.task.cpus, encoder embed bằng số CPU Spark cấp cho task."""
import types

import pyspark
import pyspark.sql
import pytest

from common import config, encoder
from common.spark import get_spark


class FakeBuilder:
    """Thay cho SparkSession.builder: ghi lại các cấu hình được đặt."""

    def __init__(self):
        self.conf = {}

    def master(self, value):
        self.conf["master"] = value
        return self

    def appName(self, value):  # noqa: N802 (tên theo API của Spark)
        self.conf["appName"] = value
        return self

    def config(self, key, value):
        self.conf[key] = value
        return self

    def getOrCreate(self):  # noqa: N802
        return self.conf


@pytest.fixture
def builder(monkeypatch):
    fake = FakeBuilder()
    monkeypatch.setattr(pyspark.sql.SparkSession, "builder", fake)
    return fake


def test_silver_gets_one_executor_running_one_task_at_a_time(builder):
    conf = get_spark("silver", cores=6, task_cpus=6)
    assert conf["spark.cores.max"] == "6" and conf["spark.executor.cores"] == "6"
    assert conf["spark.task.cpus"] == "6"


def test_small_jobs_keep_one_cpu_per_task(builder):
    conf = get_spark("article-workers")
    assert (conf["spark.cores.max"], conf["spark.executor.cores"], conf["spark.task.cpus"]) == ("1", "1", "1")


@pytest.mark.parametrize("task_cpus", [0, 3])
def test_task_cpus_must_fit_in_the_executor(builder, task_cpus):
    with pytest.raises(ValueError):
        get_spark("silver", cores=2, task_cpus=task_cpus)


def test_embed_threads_follow_the_cpus_spark_gave_the_task(monkeypatch):
    context = types.SimpleNamespace(cpus=lambda: 6)
    monkeypatch.setattr(pyspark.TaskContext, "get", classmethod(lambda cls: context))
    monkeypatch.setattr(config, "EMBED_THREADS", 2)
    assert encoder.embed_threads() == 6


@pytest.mark.parametrize("env_threads, expected", [(4, 4), (0, 1)])
def test_embed_threads_outside_spark_use_env_then_one(monkeypatch, env_threads, expected):
    monkeypatch.setattr(pyspark.TaskContext, "get", classmethod(lambda cls: None))
    monkeypatch.setattr(config, "EMBED_THREADS", env_threads)
    assert encoder.embed_threads() == expected


def test_jobs_read_their_cores_from_config():
    """Mỗi job lấy số core của mình từ config (tức .env do autotune.py sinh ra), không đặt cứng."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sources = {
        "medallion/silver_pyspark.py": 'get_spark("silver", cores=config.SILVER_CORES, task_cpus=config.SILVER_CORES)',
        "workers/article_workers.py": 'get_spark("article-workers", cores=config.WORKERS_CORES)',
        "aggregate/storage_aggregator.py": 'get_spark("storage-aggregator", cores=config.AGGREGATOR_CORES)',
    }
    for path, call in sources.items():
        assert call in (root / path).read_text(encoding="utf-8"), path
