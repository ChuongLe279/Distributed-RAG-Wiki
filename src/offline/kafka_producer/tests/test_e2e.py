"""Test end-to-end chạy file replay mẫu qua: Kafka -> workers -> Bronze -> Silver -> Milvus -> Aggregate -> Gold."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

import embedding_config
from aggregate import storage_aggregator as agg
from common import config
from common.milvus_store import count_entities, get_client
from common.schemas import CHUNK_COLUMNS, FULL_ARTICLE_COLUMNS, make_chunk_id
from common.wikitext import clean_wikitext, split_chunks
from medallion import silver_pyspark as silver
from producer import wiki_kafka_producer as wp
from workers import article_workers as aw

pytestmark = pytest.mark.integration
FIXTURE = Path(__file__).parent / "fixtures" / "replay_sample.jsonl"
MULTI, DISAMBIGUATION, REDIRECT = 1001, 1021, 1022
FINAL_REVISION = 5017
# Nhánh batch giả lập: (article_id, revision_id, title, số từ)
BATCH_ONLY = (3001, 4001, "Batch Only Article", 150)        # chỉ có ở batch
BATCH_OLDER = (1003, 4000, "Brennick Valley Railway", 120)  # stream có revision 5003 mới hơn
BATCH_NEWER = (1004, 6000, "Calloway Observatory", 230)     # batch mới hơn stream (5004)
BATCH_CHUNK_WORDS = embedding_config.CHUNK_WORDS            # CommonPipeline chia chunk 200 từ


def _pipeline(spark, replay: bool = True) -> dict:
    if replay:
        publisher = wp.Publisher(wp.make_kafka_producer())
        wp.run_replay(FIXTURE, publisher)
        assert publisher.failed == 0
    aw.run_workers(spark, once=True)
    silver.run_silver(spark, once=True)
    return agg.run_once(spark, get_client(), flush=True, retention_hours=0)


def _send(message: dict) -> None:
    publisher = wp.Publisher(wp.make_kafka_producer())
    assert publisher.publish(message)
    publisher.flush()
    assert publisher.failed == 0


def _gold(spark):
    return (spark.read.format("delta").load(config.GOLD_ARTICLE_PATH).collect(),
            spark.read.format("delta").load(config.GOLD_CHUNK_PATH).collect())


def _milvus_revisions(client, article_id: int) -> set:
    rows = client.query(collection_name=config.MILVUS_COLLECTION, filter=f"article_id == {article_id}",
                        output_fields=["revision_id"], consistency_level="Strong", limit=1000)
    return {row["revision_id"] for row in rows}


def _milvus_chunk_ids(client) -> set:
    rows = client.query(collection_name=config.MILVUS_COLLECTION, filter="article_id > 0", output_fields=["chunk_id"],
                        consistency_level="Strong", limit=10000)
    return {row["chunk_id"] for row in rows}


def _batch_text(article_id: int, n_words: int) -> str:
    return " ".join(f"batch{article_id}word{index}" for index in range(n_words))


def _seed_batch_branch(spark, root: str, index_vectors: bool = False) -> None:
    """Giả lập nhánh batch: hai bảng Delta giống CommonPipeline ghi ra (chunk có title ở đầu, kèm embedding).

    Với index_vectors=True, chunk còn được ghi vào collection Milvus dùng chung bằng index_chunk của nhánh batch.
    """
    rng = np.random.default_rng(7)
    articles, chunks = [], []
    for article_id, revision_id, title, n_words in (BATCH_ONLY, BATCH_OLDER, BATCH_NEWER):
        text = _batch_text(article_id, n_words)
        articles.append((article_id, revision_id, title, text))
        for index, passage in enumerate(split_chunks(text, BATCH_CHUNK_WORDS)):
            vector = rng.standard_normal(embedding_config.EMBEDDING_DIM).astype(np.float32)
            chunks.append((article_id, revision_id, index, embedding_config.chunk_content(title, passage),
                           (vector / np.linalg.norm(vector)).tolist()))
    article_schema = "article_id long, revision_id long, title string, content string"
    chunk_schema = "article_id long, revision_id long, chunk_index int, content string, embedding array<float>"
    spark.createDataFrame(articles, article_schema).write.format("delta").save(f"{root}/batch/articles")
    chunk_frame = spark.createDataFrame(chunks, chunk_schema)
    chunk_frame.write.format("delta").save(f"{root}/batch/chunks")
    if index_vectors:
        from offline import tasks

        tasks.index_chunk(chunk_frame, vector_store=config.MILVUS_URI, collection_name=config.MILVUS_COLLECTION)


def test_end_to_end(spark, stream_env, monkeypatch):
    client = get_client()
    root = stream_env["BRONZE_PATH"].rsplit("/bronze/", 1)[0]
    monkeypatch.setattr(config, "BATCH_ARTICLE_PATH", f"{root}/batch/articles")
    monkeypatch.setattr(config, "BATCH_CHUNK_PATH", f"{root}/batch/chunks")
    _seed_batch_branch(spark, root, index_vectors=True)
    assert count_entities(client) == sum(len(split_chunks(_batch_text(a, n), BATCH_CHUNK_WORDS))
                                         for a, _, _, n in (BATCH_ONLY, BATCH_OLDER, BATCH_NEWER))
    messages = list(wp.read_replay(FIXTURE))

    report = _pipeline(spark)
    articles, chunks = _gold(spark)
    by_id = {row.article_id: row for row in articles}
    chunks_of = {}
    for row in chunks:
        chunks_of.setdefault(row.article_id, []).append(row)

    # Gold: đúng cột, mỗi bài một dòng; trang định hướng và redirect không có trong silver lẫn gold.
    assert spark.read.format("delta").load(config.GOLD_ARTICLE_PATH).columns == FULL_ARTICLE_COLUMNS
    assert spark.read.format("delta").load(config.GOLD_CHUNK_PATH).columns == CHUNK_COLUMNS
    stream_ids = {m["article_id"] for m in messages} - {DISAMBIGUATION, REDIRECT}
    assert len(articles) == len(by_id) == 19 and set(by_id) == stream_ids | {BATCH_ONLY[0]}
    for path in (config.SILVER_ARTICLE_PATH, config.SILVER_CHUNK_PATH, config.GOLD_ARTICLE_PATH, config.GOLD_CHUNK_PATH):
        found = {row.article_id for row in spark.read.format("delta").load(path).select("article_id").collect()}
        assert not found & {DISAMBIGUATION, REDIRECT}, path
    assert set(chunks_of) == set(by_id)
    assert all(len(chunks_of[article_id]) == row.n_chunks for article_id, row in by_id.items())
    assert len({row.chunk_id for row in chunks}) == len(chunks)

    # Bài có 2 lần UPDATED: silver/gold chỉ còn chunk của revision cuối, Milvus khớp n_chunks.
    final_text = clean_wikitext(next(m for m in messages if m["revision_id"] == FINAL_REVISION)["raw_wikitext"])
    multi = by_id[MULTI]
    assert multi.revision_id == FINAL_REVISION and multi.n_chunks == len(split_chunks(final_text, config.CHUNK_WORDS))
    for path in (config.SILVER_CHUNK_PATH, config.GOLD_CHUNK_PATH):
        rows = spark.read.format("delta").load(path).where(f"article_id = {MULTI}").collect()
        assert {row.revision_id for row in rows} == {FINAL_REVISION} and len(rows) == multi.n_chunks
    assert count_entities(client, f"article_id == {MULTI}") == multi.n_chunks
    assert _milvus_revisions(client, MULTI) == {FINAL_REVISION}

    # Search bằng vector của một chunk thuộc revision cuối trả về đúng chunk_id đó ở top-1.
    target_id = make_chunk_id(MULTI, FINAL_REVISION, 0)
    vector = client.query(collection_name=config.MILVUS_COLLECTION, filter=f'chunk_id == "{target_id}"',
                          output_fields=["embedding"], consistency_level="Strong")[0]["embedding"]
    hits = client.search(collection_name=config.MILVUS_COLLECTION, data=[vector], anns_field="embedding", limit=3,
                         search_params={"metric_type": embedding_config.MILVUS_METRIC, "params": {}},
                         consistency_level="Strong")[0]
    assert hits[0].get("id", hits[0].get("chunk_id")) == target_id

    # Dimension và metric: collection do index_chunk của nhánh batch tạo, job Silver ghi tiếp vào được.
    assert len(vector) == embedding_config.EMBEDDING_DIM
    description = client.describe_collection(config.MILVUS_COLLECTION)
    embedding_field = next(f for f in description["fields"] if f["name"] == "embedding")
    assert embedding_field["params"]["dim"] == embedding_config.EMBEDDING_DIM
    assert client.describe_index(config.MILVUS_COLLECTION, "embedding_idx")["metric_type"] == embedding_config.MILVUS_METRIC

    # Gộp batch + streaming: giữ revision lớn hơn.
    assert (by_id[BATCH_ONLY[0]].source, by_id[BATCH_ONLY[0]].revision_id) == ("batch", BATCH_ONLY[1])
    assert (by_id[BATCH_OLDER[0]].source, by_id[BATCH_OLDER[0]].revision_id) == ("stream", 5003)
    assert (by_id[BATCH_NEWER[0]].source, by_id[BATCH_NEWER[0]].revision_id) == ("batch", BATCH_NEWER[1])
    assert {row.revision_id for row in chunks_of[BATCH_OLDER[0]]} == {5003}
    assert {row.revision_id for row in chunks_of[BATCH_NEWER[0]]} == {BATCH_NEWER[1]}
    assert _milvus_revisions(client, BATCH_ONLY[0]) == {BATCH_ONLY[1]}
    assert _milvus_revisions(client, BATCH_OLDER[0]) == {5003}            # vector batch cũ bị job Silver xoá
    assert _milvus_revisions(client, BATCH_NEWER[0]) == {BATCH_NEWER[1]}  # vector stream cũ bị aggregator dọn
    # Collection dùng chung chứa đúng các chunk của Gold, của cả hai nhánh.
    assert _milvus_chunk_ids(client) == {row.chunk_id for row in chunks}
    assert count_entities(client) == len(chunks)

    # Bảng của CommonPipeline được đưa về cột của Gold: title tách khỏi đầu passage, các cột thiếu được tính lại.
    batch_only = by_id[BATCH_ONLY[0]]
    assert (batch_only.title, batch_only.clean_text) == (BATCH_ONLY[2], _batch_text(BATCH_ONLY[0], BATCH_ONLY[3]))
    assert batch_only.n_words == BATCH_ONLY[3] and batch_only.updated_at is None
    newer_chunks = sorted(chunks_of[BATCH_NEWER[0]], key=lambda row: row.chunk_idx)
    assert [row.passage for row in newer_chunks] == split_chunks(_batch_text(BATCH_NEWER[0], BATCH_NEWER[3]),
                                                                 BATCH_CHUNK_WORDS)
    assert [row.chunk_id for row in newer_chunks] == [make_chunk_id(BATCH_NEWER[0], BATCH_NEWER[1], index)
                                                      for index in range(len(newer_chunks))]
    assert all(row.title == BATCH_NEWER[2] and row.n_words == len(row.passage.split()) for row in newer_chunks)

    # Thống kê của aggregator.
    assert report["gold_full_article_by_source"] == {"stream": 17, "batch": 2}
    assert sum(report["gold_chunks_by_source"].values()) == len(chunks)
    assert report["milvus"]["entities"] == len(chunks)
    assert report["milvus"]["compaction_state"] == "Completed"
    assert len(report["milvus"]["persistent_segments"]) >= 1
    operations = {row.operation for row in spark.sql(f"DESCRIBE HISTORY delta.`{config.GOLD_CHUNK_PATH}`").collect()}
    assert {"MERGE", "OPTIMIZE"} <= operations and any(op.startswith("VACUUM") for op in operations)

    # Chạy lại toàn bộ lần nữa với cùng dữ liệu: số dòng và số entity không đổi.
    before = (len(articles), len(chunks), count_entities(client),
              spark.read.format("delta").load(config.SILVER_ARTICLE_PATH).count(),
              spark.read.format("delta").load(config.SILVER_CHUNK_PATH).count())
    _pipeline(spark)
    articles_again, chunks_again = _gold(spark)
    after = (len(articles_again), len(chunks_again), count_entities(client),
             spark.read.format("delta").load(config.SILVER_ARTICLE_PATH).count(),
             spark.read.format("delta").load(config.SILVER_CHUNK_PATH).count())
    assert after == before
    assert sorted(row.chunk_id for row in chunks_again) == sorted(row.chunk_id for row in chunks)

    # Hai bản UPDATED theo thứ tự ngược (revision lớn trước): kết quả vẫn giữ revision lớn.
    base = {"article_id": 1005, "title": "Dunmere Abbey", "event_type": "UPDATED", "source": "replay"}
    newer = "The abbey church was restored and reopened to visitors after a long campaign. " * 20
    older = "An earlier draft said the abbey was closed to the public for many years. " * 10
    _send({**base, "revision_id": 9502, "raw_wikitext": newer, "event_time": "2026-03-01T10:00:00Z"})
    _pipeline(spark, replay=False)
    _send({**base, "revision_id": 9501, "raw_wikitext": older, "event_time": "2026-03-01T09:00:00Z"})
    _pipeline(spark, replay=False)
    articles_final, chunks_final = _gold(spark)
    abbey = next(row for row in articles_final if row.article_id == 1005)
    assert abbey.revision_id == 9502 and "restored" in abbey.clean_text
    for path in (config.SILVER_CHUNK_PATH, config.GOLD_CHUNK_PATH):       # chunk của revision 5005 cũ đã bị thay
        rows = spark.read.format("delta").load(path).where("article_id = 1005").collect()
        assert {row.revision_id for row in rows} == {9502} and len(rows) == abbey.n_chunks
    assert _milvus_revisions(client, 1005) == {9502}
    assert count_entities(client, "article_id == 1005") == abbey.n_chunks
    assert len(articles_final) == 19
    assert count_entities(client) == len(chunks_final)

    # Chuẩn bị sharding: xuất một shard ra Parquet. Mọi chunk của Gold đều có vector, của nhánh nào cũng vậy.
    for shard in (0, 2):
        out = f"{root}/export/shard_{shard}"
        summary = agg.export_shard(shard, out, spark, client)
        expected_chunks = [row for row in chunks_final if row.shard_id == shard]
        exported_chunks = spark.read.parquet(f"{out}/chunks").collect()
        exported_vectors = spark.read.parquet(f"{out}/vectors").collect()
        assert summary == {"shard_id": shard, "articles": len({r.article_id for r in expected_chunks}),
                           "chunks": len(expected_chunks), "vectors": len(expected_chunks)}
        assert {row.shard_id for row in exported_chunks} == {shard}
        assert {row.chunk_id for row in exported_vectors} == {row.chunk_id for row in expected_chunks}
        assert all(len(row.embedding) == embedding_config.EMBEDDING_DIM for row in exported_vectors)
    assert {row.article_id for row in spark.read.parquet(f"{root}/export/shard_2/full_article").collect()} == {25000007, 25000008}


def test_batch_tables_with_gold_columns(spark, stream_env, monkeypatch):
    """Bảng batch đã có đủ cột của Gold, chỉ khác tên cột revision: đổi tên bằng BATCH_COLUMN_MAP."""
    root = stream_env["BRONZE_PATH"].rsplit("/bronze/", 1)[0]
    monkeypatch.setattr(config, "BATCH_ARTICLE_PATH", f"{root}/batch/full_article")
    monkeypatch.setattr(config, "BATCH_CHUNK_PATH", f"{root}/batch/chunks")
    monkeypatch.setattr(config, "BATCH_COLUMN_MAP", {"rev_id": "revision_id"})
    article_id, revision_id, title, n_words = BATCH_ONLY
    text = _batch_text(article_id, n_words)
    passages = split_chunks(text, 100)
    shard = config.shard_id(article_id)
    article_schema = ("article_id long, rev_id long, title string, clean_text string, n_words int, n_chunks int, "
                      "updated_at timestamp, source string, shard_id int")
    chunk_schema = ("chunk_id string, article_id long, rev_id long, chunk_idx int, title string, passage string, "
                    "n_words int, source string, shard_id int")
    articles = [(article_id, revision_id, title, text, n_words, len(passages),
                 datetime(2025, 12, 1, tzinfo=timezone.utc), "batch", shard)]
    chunks = [(make_chunk_id(article_id, revision_id, index), article_id, revision_id, index, title, passage,
               len(passage.split()), "batch", shard) for index, passage in enumerate(passages)]
    spark.createDataFrame(articles, article_schema).write.format("delta").save(f"{root}/batch/full_article")
    spark.createDataFrame(chunks, chunk_schema).write.format("delta").save(f"{root}/batch/chunks")

    agg.aggregate_delta(spark)
    gold_articles, gold_chunks = _gold(spark)
    assert [(row.article_id, row.revision_id, row.source, row.n_chunks) for row in gold_articles] == [
        (article_id, revision_id, "batch", len(passages))]
    assert sorted((row.chunk_id, row.passage) for row in gold_chunks) == sorted(
        (chunk_id, passage) for chunk_id, _, _, _, _, passage, _, _, _ in chunks)


def test_tombstone_removes_batch_article_of_same_revision(spark, stream_env, monkeypatch):
    """Bài định hướng đã vào Gold từ batch bị gỡ khi nhánh streaming đánh dấu cùng revision."""
    root = stream_env["BRONZE_PATH"].rsplit("/bronze/", 1)[0]
    monkeypatch.setattr(config, "BATCH_ARTICLE_PATH", f"{root}/batch/articles")
    monkeypatch.setattr(config, "BATCH_CHUNK_PATH", f"{root}/batch/chunks")
    _seed_batch_branch(spark, root, index_vectors=True)
    agg.aggregate_delta(spark)
    assert {row.article_id for row in _gold(spark)[0]} == {BATCH_ONLY[0], BATCH_OLDER[0], BATCH_NEWER[0]}

    state = [(BATCH_ONLY[0], BATCH_ONLY[1], "disambiguation", datetime.now(timezone.utc))]
    (spark.createDataFrame(state, "article_id long, revision_id long, kind string, processed_at timestamp")
     .write.format("delta").mode("append").save(config.SILVER_STATE_PATH))
    agg.aggregate_delta(spark)
    articles, chunks = _gold(spark)
    assert {row.article_id for row in articles} == {row.article_id for row in chunks} == {BATCH_OLDER[0], BATCH_NEWER[0]}
    # Vector batch của bài định hướng cũng bị xoá khỏi collection dùng chung; hai bài còn lại giữ nguyên.
    client = get_client()
    assert count_entities(client, f"article_id == {BATCH_ONLY[0]}") == 0
    assert _milvus_revisions(client, BATCH_OLDER[0]) == {BATCH_OLDER[1]}
    assert _milvus_revisions(client, BATCH_NEWER[0]) == {BATCH_NEWER[1]}
