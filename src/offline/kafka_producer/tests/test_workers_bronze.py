"""Test workers và Bronze: Kafka worker -> Bronze, message lỗi -> DLQ."""
import json
from pathlib import Path

import pytest

from common import config
from medallion.bronze_ingestion import BRONZE_COLUMNS
from producer import wiki_kafka_producer as wp
from tests.test_replay_kafka import _consume_all
from workers import article_workers as aw

FIXTURE = Path(__file__).parent / "fixtures" / "replay_sample.jsonl"
VALID = {
    "article_id": 7, "revision_id": 70, "title": "T", "raw_wikitext": "w",
    "event_type": "NEW", "event_time": "2026-01-05T08:00:00Z", "source": "replay",
}


# unit

def test_dlq_reason_accepts_valid_message():
    assert aw.dlq_reason(json.dumps(VALID)) is None


@pytest.mark.parametrize("value, expected", [
    (None, "rỗng"),
    ("{not json", "JSON hỏng"),
    ("[1, 2]", "JSON object"),
    (json.dumps({k: v for k, v in VALID.items() if k != "revision_id"}), "revision_id"),
    (json.dumps({**VALID, "article_id": 7.5}), "article_id"),
    (json.dumps({**VALID, "article_id": 2**70}), "article_id"),
    (json.dumps({**VALID, "event_type": "DELETED"}), "event_type"),
])
def test_dlq_reason_rejects_bad_messages(value, expected):
    assert expected in aw.dlq_reason(value)


# tích hợp

def _produce_raw(topic: str, key: str, value: bytes) -> None:
    producer = wp.make_kafka_producer()
    producer.produce(topic, key=key.encode(), value=value)
    assert producer.flush(30) == 0


@pytest.mark.integration
def test_workers_write_bronze_and_dlq(spark, stream_env):
    expected = list(wp.read_replay(FIXTURE))
    publisher = wp.Publisher(wp.make_kafka_producer())
    wp.run_replay(FIXTURE, publisher)
    assert publisher.sent == len(expected)
    missing_field = {k: v for k, v in VALID.items() if k != "raw_wikitext"}
    _produce_raw(config.TOPIC_NEW, "bad1", b"{this is not json")
    _produce_raw(config.TOPIC_NEW, "bad2", json.dumps(missing_field).encode())
    _produce_raw(config.TOPIC_UPDATED, "bad3", json.dumps({**VALID, "event_type": "DELETED"}).encode())

    aw.run_workers(spark, once=True)

    bronze = spark.read.format("delta").load(config.BRONZE_PATH)
    assert bronze.columns == BRONZE_COLUMNS
    types = dict(bronze.dtypes)
    assert types["article_id"] == "bigint" and types["revision_id"] == "bigint"
    assert types["event_time"] == "timestamp" and types["ingest_time"] == "timestamp"
    assert types["ingest_date"] == "date" and types["kafka_offset"] == "bigint"
    rows = bronze.collect()
    assert len(rows) == len(expected)                                   # 22 hợp lệ, 3 lỗi không vào Bronze
    assert sorted((r.article_id, r.revision_id) for r in rows) == sorted((m["article_id"], m["revision_id"]) for m in expected)

    # Bronze không gộp bản trùng: bài 1001 giữ cả 3 revision.
    assert sorted(r.revision_id for r in rows if r.article_id == 1001) == [5001, 5008, 5017]
    # Metadata Kafka đúng topic và không trùng vị trí.
    for row in rows:
        assert row.kafka_topic == (config.TOPIC_NEW if row.event_type == "NEW" else config.TOPIC_UPDATED)
        assert row.ingest_time is not None and row.ingest_date == row.ingest_time.date()
    assert len({(r.kafka_topic, r.kafka_partition, r.kafka_offset) for r in rows}) == len(rows)
    original = {m["revision_id"]: m for m in expected}
    sample = next(r for r in rows if r.revision_id == 5009)
    assert sample.raw_wikitext == original[5009]["raw_wikitext"]       # wikitext giữ nguyên
    assert sample.event_time.strftime("%Y-%m-%dT%H:%M:%SZ") == original[5009]["event_time"]

    # Bảng partition theo ingest_date.
    detail = spark.sql(f"DESCRIBE DETAIL delta.`{config.BRONZE_PATH}`").collect()[0]
    assert list(detail.partitionColumns) == ["ingest_date"]

    # Message lỗi vào DLQ kèm lý do và vị trí gốc.
    dead = [json.loads(record.value()) for record in _consume_all(config.TOPIC_DLQ, 3)]
    assert len(dead) == 3
    reasons = sorted(item["reason"] for item in dead)
    assert any("JSON hỏng" in reason for reason in reasons)
    assert any("raw_wikitext" in reason for reason in reasons)
    assert any("event_type" in reason for reason in reasons)
    by_topic = {item["source_topic"] for item in dead}
    assert by_topic == {config.TOPIC_NEW, config.TOPIC_UPDATED}
    assert all({"raw_value", "source_partition", "source_offset", "failed_at"} <= set(item) for item in dead)

    # Chạy lại worker: checkpoint giữ vị trí, không ghi thêm.
    aw.run_workers(spark, once=True)
    assert spark.read.format("delta").load(config.BRONZE_PATH).count() == len(expected)
    assert len(_consume_all(config.TOPIC_DLQ, 3)) == 3

    # Phát lại đúng micro-batch 0 (giả lập chết giữa chừng rồi chạy lại): Bronze không có dòng trùng.
    replayed = (
        spark.read.format("kafka")
        .option("kafka.bootstrap.servers", config.KAFKA_BOOTSTRAP)
        .option("subscribe", config.TOPIC_NEW).option("startingOffsets", "earliest").load()
    )
    aw.process_batch(replayed, 0, aw.WORKER_NEW)
    assert spark.read.format("delta").load(config.BRONZE_PATH).count() == len(expected)
