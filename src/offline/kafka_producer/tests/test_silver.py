"""Test tích hợp Silver: Bronze -> Silver (làm sạch, chunk, embed BGE-M3, Milvus, xoá bản cũ)."""
import json
from pathlib import Path

import numpy as np
import pytest

import embedding_config
from common import config
from common.milvus_store import count_entities, get_client
from common.schemas import CHUNK_COLUMNS, FULL_ARTICLE_COLUMNS
from common.wikitext import clean_wikitext, split_chunks
from medallion import silver_pyspark as silver
from producer import wiki_kafka_producer as wp
from workers import article_workers as aw

pytestmark = pytest.mark.integration
FIXTURE = Path(__file__).parent / "fixtures" / "replay_sample.jsonl"
MULTI, RICH, DISAMBIGUATION, REDIRECT = 1001, 1020, 1021, 1022
FINAL_REVISION = 5017


def _pipeline(spark, replay: bool = True) -> None:
    if replay:
        publisher = wp.Publisher(wp.make_kafka_producer())
        wp.run_replay(FIXTURE, publisher)
        assert publisher.failed == 0
    aw.run_workers(spark, once=True)
    silver.run_silver(spark, once=True)


def _send(message: dict) -> None:
    publisher = wp.Publisher(wp.make_kafka_producer())
    assert publisher.publish(message)
    publisher.flush()
    assert publisher.failed == 0


def _tables(spark):
    articles = spark.read.format("delta").load(config.SILVER_ARTICLE_PATH).collect()
    chunks = spark.read.format("delta").load(config.SILVER_CHUNK_PATH).collect()
    return articles, chunks


def _milvus_rows(client, filter: str, fields: list[str]) -> list[dict]:
    return client.query(collection_name=config.MILVUS_COLLECTION, filter=filter, output_fields=fields,
                        consistency_level="Strong", limit=1000)


def test_silver_end_to_end(spark, stream_env):
    messages = list(wp.read_replay(FIXTURE))
    _pipeline(spark)
    client = get_client()
    articles, chunks = _tables(spark)
    article_ids = {row.article_id for row in articles}
    expected_ids = {m["article_id"] for m in messages} - {DISAMBIGUATION, REDIRECT}

    # Bảng Silver: đúng cột, mỗi bài một dòng, trang định hướng và redirect bị loại.
    assert spark.read.format("delta").load(config.SILVER_ARTICLE_PATH).columns == FULL_ARTICLE_COLUMNS
    assert spark.read.format("delta").load(config.SILVER_CHUNK_PATH).columns == CHUNK_COLUMNS
    assert len(articles) == len(article_ids) == 18 and article_ids == expected_ids
    assert not {DISAMBIGUATION, REDIRECT} & {row.article_id for row in chunks}
    for path in (config.SILVER_ARTICLE_PATH, config.SILVER_CHUNK_PATH):
        detail = spark.sql(f"DESCRIBE DETAIL delta.`{path}`").collect()[0]
        assert list(detail.partitionColumns) == ["shard_id"]

    # Bài có 2 lần UPDATED: chỉ còn revision cuối.
    multi = next(row for row in articles if row.article_id == MULTI)
    final_text = clean_wikitext(next(m for m in messages if m["revision_id"] == FINAL_REVISION)["raw_wikitext"])
    assert multi.revision_id == FINAL_REVISION and multi.clean_text == final_text
    assert multi.n_words == len(final_text.split()) and multi.n_chunks == len(split_chunks(final_text, config.CHUNK_WORDS))
    multi_chunks = sorted((row for row in chunks if row.article_id == MULTI), key=lambda row: row.chunk_idx)
    assert {row.revision_id for row in multi_chunks} == {FINAL_REVISION}
    assert [row.passage for row in multi_chunks] == split_chunks(final_text, config.CHUNK_WORDS)
    assert [row.chunk_id for row in multi_chunks] == [f"{MULTI}:{FINAL_REVISION}:{i}" for i in range(multi.n_chunks)]

    # Mọi bài: chunk rời nhau, đủ CHUNK_WORDS từ trừ khối cuối, khớp full_article.
    by_article = {}
    for row in chunks:
        by_article.setdefault(row.article_id, []).append(row)
    assert set(by_article) == article_ids
    for article in articles:
        rows = sorted(by_article[article.article_id], key=lambda row: row.chunk_idx)
        assert len(rows) == article.n_chunks and [row.chunk_idx for row in rows] == list(range(len(rows)))
        assert all(row.n_words == len(row.passage.split()) for row in rows)
        assert all(row.n_words == config.CHUNK_WORDS for row in rows[:-1]) and 1 <= rows[-1].n_words <= config.CHUNK_WORDS
        assert " ".join(row.passage for row in rows).split() == article.clean_text.split()
        assert all(row.title == article.title and row.source == "stream" for row in rows)
        assert all(row.shard_id == config.shard_id(row.article_id) == article.shard_id for row in rows)
    assert {row.shard_id for row in articles} == {0, 1, 2}

    # Bài có bảng, infobox, danh sách: chỉ còn văn xuôi.
    rich_text = " ".join(row.passage for row in by_article[RICH])
    assert "fishing town" in rich_text
    for banned in ["Infobox", "wikitable", "Boats registered", "Customs House", "Category"]:
        assert banned not in rich_text

    # Milvus: số entity khớp Silver, bài UPDATED chỉ còn vector của revision cuối.
    assert count_entities(client) == len(chunks)
    assert count_entities(client, f"article_id == {MULTI}") == multi.n_chunks
    assert count_entities(client, f"article_id == {MULTI} and revision_id < {FINAL_REVISION}") == 0
    assert count_entities(client, f"article_id in [{DISAMBIGUATION}, {REDIRECT}]") == 0
    stored = _milvus_rows(client, "article_id > 0",
                          ["chunk_id", "article_id", "revision_id", "chunk_index", "shard_id", "source", "content"])
    assert {row["chunk_id"] for row in stored} == {row.chunk_id for row in chunks}
    assert all(row["source"] == "stream" and row["shard_id"] == config.shard_id(row["article_id"]) for row in stored)
    # Trường content và chunk_index theo cách nhánh batch ghi, để phần online đọc được chunk streaming.
    by_chunk_id = {row.chunk_id: row for row in chunks}
    for row in stored:
        chunk = by_chunk_id[row["chunk_id"]]
        assert row["chunk_index"] == chunk.chunk_idx
        assert row["content"] == embedding_config.chunk_content(chunk.title, chunk.passage)

    # Dimension và metric: cùng model BGE-M3 và metric COSINE với nhánh batch và phần online.
    description = client.describe_collection(config.MILVUS_COLLECTION)
    embedding_field = next(field for field in description["fields"] if field["name"] == "embedding")
    assert embedding_field["params"]["dim"] == embedding_config.EMBEDDING_DIM
    index = client.describe_index(config.MILVUS_COLLECTION, "embedding_idx")
    assert index["metric_type"] == embedding_config.MILVUS_METRIC
    target_id = multi_chunks[0].chunk_id
    vector = _milvus_rows(client, f'chunk_id == "{target_id}"', ["embedding"])[0]["embedding"]
    assert len(vector) == embedding_config.EMBEDDING_DIM
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-3            # đã chuẩn hoá L2

    # Search bằng vector của một chunk thuộc revision cuối trả về đúng chunk đó ở top-1.
    hits = client.search(
        collection_name=config.MILVUS_COLLECTION, data=[vector], anns_field="embedding", limit=3,
        search_params={"metric_type": embedding_config.MILVUS_METRIC, "params": {}}, output_fields=["revision_id"],
        consistency_level="Strong",
    )[0]
    assert hits[0].get("id", hits[0].get("chunk_id")) == target_id and hits[0]["entity"]["revision_id"] == FINAL_REVISION

    # Chạy lại toàn bộ với cùng dữ liệu: số dòng và số entity không đổi.
    before = (len(articles), len(chunks), count_entities(client))
    _pipeline(spark)
    articles_again, chunks_again = _tables(spark)
    assert (len(articles_again), len(chunks_again), count_entities(client)) == before
    assert sorted(row.chunk_id for row in chunks_again) == sorted(row.chunk_id for row in chunks)

    # Hai bản UPDATED đến theo thứ tự ngược (revision lớn trước): vẫn giữ revision lớn.
    base = {"article_id": 2001, "title": "Reverse Order", "event_type": "UPDATED",
            "event_time": "2026-02-01T10:00:00Z", "source": "replay"}
    newer_text = "The newer revision of this article describes a windmill on a hill. " * 30
    older_text = "The older revision of this article describes a bakery in a town. " * 12
    _send({**base, "revision_id": 9002, "raw_wikitext": newer_text})
    _pipeline(spark, replay=False)
    _send({**base, "revision_id": 9001, "raw_wikitext": older_text, "event_time": "2026-02-01T09:00:00Z"})
    _pipeline(spark, replay=False)
    articles_final, chunks_final = _tables(spark)
    reverse = next(row for row in articles_final if row.article_id == 2001)
    assert reverse.revision_id == 9002 and "windmill" in reverse.clean_text
    assert {row.revision_id for row in chunks_final if row.article_id == 2001} == {9002}
    assert count_entities(client, "article_id == 2001") == reverse.n_chunks
    assert count_entities(client, "article_id == 2001 and revision_id == 9001") == 0

    # Bài bị sửa thành redirect: chunk, vector và dòng full_article của bản cũ bị gỡ.
    _send({"article_id": 1002, "revision_id": 9100, "title": "Aldermoor Lighthouse", "event_type": "UPDATED",
           "event_time": "2026-02-02T10:00:00Z", "source": "replay", "raw_wikitext": "#REDIRECT [[Tarn Hollow]]"})
    _pipeline(spark, replay=False)
    articles_last, chunks_last = _tables(spark)
    assert 1002 not in {row.article_id for row in articles_last}
    assert 1002 not in {row.article_id for row in chunks_last}
    assert count_entities(client, "article_id == 1002") == 0
    assert count_entities(client) == len(chunks_last)


def test_batch_retry_after_crash_is_idempotent(spark, stream_env):
    """Job chết sau khi ghi Milvus nhưng trước khi ghi full_article: chạy lại cho kết quả như chạy một lần."""
    publisher = wp.Publisher(wp.make_kafka_producer())
    wp.run_replay(FIXTURE, publisher)
    aw.run_workers(spark, once=True)

    def crash(*_args, **_kwargs):
        raise RuntimeError("giả lập sự cố giữa micro-batch")

    original = silver.delete_parquet
    silver.delete_parquet = crash
    try:
        with pytest.raises(Exception, match="giả lập sự cố"):
            silver.run_silver(spark, once=True)
    finally:
        silver.delete_parquet = original
    client = get_client()
    partial_articles, partial_chunks = _tables(spark)
    assert len(partial_articles) == 0 and len(partial_chunks) > 0     # dở dang: có chunk, chưa có full_article

    silver.run_silver(spark, once=True)
    articles, chunks = _tables(spark)
    assert len(articles) == 18
    assert {row.revision_id for row in chunks if row.article_id == MULTI} == {FINAL_REVISION}
    assert len(chunks) == sum(row.n_chunks for row in articles)
    assert count_entities(client) == len(chunks)
    assert len({row.chunk_id for row in chunks}) == len(chunks)
