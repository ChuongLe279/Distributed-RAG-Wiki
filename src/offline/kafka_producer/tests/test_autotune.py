"""Unit test cho src/scripts/autotune.py: chia CPU, RAM của Docker và ghi .env."""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "autotune.py"
spec = importlib.util.spec_from_file_location("autotune", SCRIPT)
autotune = importlib.util.module_from_spec(spec)
sys.modules["autotune"] = autotune  # dataclass cần module có trong sys.modules
spec.loader.exec_module(autotune)

GIB = 1024 ** 3


def gib(value: float) -> int:
    return int(value * GIB)


def test_this_machine_8_cpu_23_5_gib():
    plan = autotune.plan(8, gib(23.5))
    # 8 CPU - 1 workers - 1 aggregator - 1 cho Kafka, Milvus và các driver
    assert (plan.silver_cores, plan.embed_threads, plan.workers_cores, plan.aggregator_cores) == (5, 5, 1, 1)
    assert plan.worker_cores == 8  # 5 + 1 + 1 + 1 core dư
    assert plan.worker_memory_mb == 2500
    assert plan.encoder_batch == 8
    assert plan.fits and not plan.warnings
    assert not any("RAM vừa đủ" in reason for reason in plan.reasons)
    limits = plan.mem_limits_mb
    assert limits["app"] == 5120
    assert limits["spark-worker"] >= 7680
    assert limits["milvus"] == autotune.MILVUS_MAX_MB
    assert limits["kafka"] == 768 and limits["etcd"] == 256


def test_wsl_with_12_gb_8_cpu():
    """memory=12GB trong .wslconfig: docker info báo khoảng 11,7 GiB."""
    plan = autotune.plan(8, gib(11.68))
    assert plan.silver_cores == 5 and plan.embed_threads == 5
    assert plan.encoder_batch == 8
    assert plan.fits and not plan.warnings
    assert plan.mem_limits_mb["milvus"] == autotune.MILVUS_MIN_MB
    # Không hạ giới hạn của app và spark-worker xuống sát đỉnh.
    assert plan.mem_limits_mb["app"] == 5120
    assert plan.mem_limits_mb["spark-worker"] >= 7680
    assert any("RAM vừa đủ" in reason for reason in plan.reasons)


def test_16_gb_machine_with_default_wsl_4_cpu_8_gib():
    plan = autotune.plan(4, gib(7.7))
    assert (plan.silver_cores, plan.embed_threads) == (2, 2)
    assert plan.worker_cores == 5
    assert plan.encoder_batch == 8
    assert not plan.fits
    [warning] = plan.warnings
    for text in (".wslconfig", "memory=12GB", "swap=8GB", "wsl --shutdown"):
        assert text in warning


def test_sixteen_cpus_reserve_two_for_services():
    plan = autotune.plan(16, gib(30))
    assert plan.silver_cores == 12 and plan.worker_cores == 15


def test_more_embed_threads_cost_a_little_more_memory():
    assert autotune.worker_peak_gib(6) > autotune.worker_peak_gib(2) == autotune.PEAK_GIB["spark-worker"]


def test_one_cpu_still_gives_silver_one_core():
    plan = autotune.plan(1, gib(16))
    assert plan.silver_cores == 1 and plan.embed_threads == 1
    assert any("CPU" in warning for warning in plan.warnings)


@pytest.mark.parametrize("cpus, mem", [(0, gib(8)), (4, 0)])
def test_rejects_impossible_resources(cpus, mem):
    with pytest.raises(ValueError):
        autotune.plan(cpus, mem)


def test_env_covers_every_owned_key():
    assert set(autotune.plan(8, gib(23.5)).env()) == set(autotune.OWNED_KEYS)


def test_compose_reads_every_owned_key():
    compose = (SCRIPT.parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    for key in autotune.OWNED_KEYS:
        assert "${" + key + ":-" in compose, key


def test_merge_env_keeps_foreign_keys_and_replaces_owned_ones():
    existing = "# của user\nWIKI_CONTACT=me@example.org\nENCODER_BATCH=32\nHUGGING_FACE = token\n"
    merged = autotune.merge_env(existing, {"ENCODER_BATCH": "8", "SILVER_CORES": "6"})
    lines = merged.splitlines()
    assert lines[:3] == ["# của user", "WIKI_CONTACT=me@example.org", "HUGGING_FACE = token"]
    assert "ENCODER_BATCH=32" not in lines
    assert lines[-4:] == [autotune.BEGIN_MARK, "ENCODER_BATCH=8", "SILVER_CORES=6", autotune.END_MARK]
    # Chạy lại cho cùng kết quả, không nhân đôi khối.
    assert autotune.merge_env(merged, {"ENCODER_BATCH": "8", "SILVER_CORES": "6"}) == merged


def test_merge_env_on_empty_file():
    assert autotune.merge_env("", {"A": "1"}) == f"{autotune.BEGIN_MARK}\nA=1\n{autotune.END_MARK}\n"


def test_main_writes_env_without_docker(tmp_path, monkeypatch, capsys):
    def no_docker(*args, **kwargs):
        raise AssertionError("không được gọi docker khi đã có --cpus và --mem-gib")

    monkeypatch.setattr(autotune.subprocess, "run", no_docker)
    env_file = tmp_path / ".env"
    env_file.write_text("WIKI_CONTACT=me@example.org\n", encoding="utf-8")
    assert autotune.main(["--cpus", "8", "--mem-gib", "23.5", "--env-file", str(env_file)]) == 0
    text = env_file.read_text(encoding="utf-8")
    assert text.startswith("WIKI_CONTACT=me@example.org\n")
    assert "SILVER_CORES=5\n" in text and "SPARK_WORKER_CORES=8\n" in text
    assert "Silver 5 core" in capsys.readouterr().out


def test_dry_run_does_not_write(tmp_path):
    env_file = tmp_path / ".env"
    autotune.main(["--cpus", "4", "--mem-gib", "7.7", "--env-file", str(env_file), "--dry-run"])
    assert not env_file.exists()


def test_reads_docker_info(monkeypatch):
    class Done:
        stdout = '{"NCPU": 8, "MemTotal": 25203200000, "ServerVersion": "29.8.2"}'

    monkeypatch.setattr(autotune.subprocess, "run", lambda *args, **kwargs: Done())
    assert autotune.docker_resources() == (8, 25203200000)
