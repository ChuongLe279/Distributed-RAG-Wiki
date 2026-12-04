"""Unit test cho src/embedding_config.py: schema collection chung, model, và cách ba phần (batch, streaming, online) dùng nó.

Không cần Docker và không tải BGE-M3: client Milvus và model đều là bản giả.
"""
import sys
import types

import numpy as np
import pandas as pd
import pytest
from pymilvus import DataType, FunctionType, MilvusClient

import embedding_config
from common import config, encoder
from medallion.silver_pyspark import milvus_rows

EXPECTED_FIELDS = {
    "chunk_id": DataType.VARCHAR, "article_id": DataType.INT64, "revision_id": DataType.INT64,
    "chunk_index": DataType.INT64, "shard_id": DataType.INT32, "source": DataType.VARCHAR,
    "content": DataType.VARCHAR, "content_sparse": DataType.SPARSE_FLOAT_VECTOR, "embedding": DataType.FLOAT_VECTOR,
}


def _description(schema, auto_id: bool = False) -> dict:
    """Giả lập kết quả describe_collection của pymilvus cho một schema."""
    fields = []
    for field in schema.fields:
        entry = {"name": field.name, "type": field.dtype, "params": dict(field.params)}
        if field.is_primary:
            entry["is_primary"] = True
        fields.append(entry)
    return {"collection_name": "c", "auto_id": auto_id, "fields": fields}


def _old_streaming_schema():
    """Collection wiki_passages của nhánh streaming trước khi gộp: DPR 768 chiều, trường passage."""
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("article_id", DataType.INT64)
    schema.add_field("revision_id", DataType.INT64)
    schema.add_field("shard_id", DataType.INT32)
    schema.add_field("source", DataType.VARCHAR, max_length=8)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=768)
    schema.add_field("passage", DataType.VARCHAR, max_length=8192)
    return schema


def _old_batch_schema():
    """Collection wiki_chunks_v2 do index_chunk của nhánh batch tạo trước khi gộp: chưa có shard_id và source."""
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("article_id", DataType.INT64)
    schema.add_field("revision_id", DataType.INT64)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("content", DataType.VARCHAR, max_length=65535)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=1024)
    return schema


class FakeMilvus:
    """Client Milvus giả, ghi lại các lệnh. ``existing`` là kết quả describe_collection; None nghĩa là chưa có."""

    prepare_index_params = staticmethod(MilvusClient.prepare_index_params)

    def __init__(self, existing: dict | None = None):
        self.existing = existing
        self.calls: list[tuple] = []

    def has_collection(self, name):
        self.calls.append(("has_collection", name))
        return self.existing is not None

    def describe_collection(self, collection_name):
        return self.existing

    def create_collection(self, **kwargs):
        self.calls.append(("create_collection", kwargs))

    def load_collection(self, name):
        self.calls.append(("load_collection", name))


@pytest.fixture
def fake_models(monkeypatch):
    """Thay sentence_transformers bằng model giả để test không tải BGE-M3 (2,3 GB). Trả về các model đã tạo."""
    created = []

    class FakeModel:
        def __init__(self, name):
            self.name = name
            self.max_seq_length = 8192
            self.calls = []
            created.append(self)

        def encode(self, texts, **kwargs):
            self.calls.append((list(texts), kwargs))
            return [[float(len(text)), 0.0, 0.0] for text in texts]

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    embedding_config._load_model.cache_clear()
    yield created
    embedding_config._load_model.cache_clear()


# Schema và index

def test_collection_schema_has_the_fields_of_both_branches():
    schema = embedding_config.build_collection_schema()
    fields = {field.name: field for field in schema.fields}
    assert {name: field.dtype for name, field in fields.items()} == EXPECTED_FIELDS
    assert [field.name for field in schema.fields if field.is_primary] == ["chunk_id"]
    assert not schema.auto_id and not schema.enable_dynamic_field
    assert fields["embedding"].params["dim"] == embedding_config.EMBEDDING_DIM == 1024
    assert fields["content"].params == {"max_length": embedding_config.CONTENT_MAX_BYTES, "enable_analyzer": True}
    [bm25] = schema.functions
    assert (bm25.type, bm25.input_field_names, bm25.output_field_names) == (
        FunctionType.BM25, ["content"], ["content_sparse"])
    # Khi ghi phải gửi mọi trường, trừ content_sparse do hàm BM25 của Milvus tự tính.
    assert set(embedding_config.MILVUS_FIELDS) == set(fields) - {"content_sparse"}


def test_index_params():
    indexes = {index.field_name: index.to_dict() for index in embedding_config.build_index_params(MilvusClient)}
    assert set(indexes) == {"embedding", "article_id", "content_sparse"}
    assert indexes["embedding"]["index_name"] == "embedding_idx"
    assert (indexes["embedding"]["index_type"], indexes["embedding"]["metric_type"]) == ("AUTOINDEX", "COSINE")
    assert embedding_config.MILVUS_METRIC == "COSINE"
    assert indexes["article_id"]["index_type"] == "INVERTED"
    assert (indexes["content_sparse"]["index_type"], indexes["content_sparse"]["metric_type"]) == (
        "SPARSE_INVERTED_INDEX", "BM25")


def test_ensure_collection_creates_a_missing_collection_then_loads_it():
    client = FakeMilvus()
    assert embedding_config.ensure_collection(client, "c") == "c"
    assert [call[0] for call in client.calls] == ["has_collection", "create_collection", "load_collection"]
    created = client.calls[1][1]
    assert created["collection_name"] == "c" and created["consistency_level"] == "Bounded"
    assert [field.name for field in created["schema"].fields] == list(EXPECTED_FIELDS)
    assert {index.field_name for index in created["index_params"]} == {"embedding", "article_id", "content_sparse"}


def test_ensure_collection_keeps_a_collection_with_the_shared_schema():
    client = FakeMilvus(_description(embedding_config.build_collection_schema()))
    embedding_config.ensure_collection(client, "c")
    assert client.calls == [("has_collection", "c"), ("load_collection", "c")]


@pytest.mark.parametrize("description, problem", [
    (_description(_old_streaming_schema()), "768 chiều"),
    (_description(_old_streaming_schema()), "chunk_index"),
    (_description(_old_batch_schema()), "shard_id"),
    (_description(embedding_config.build_collection_schema(), auto_id=True), "khoá chính"),
])
def test_ensure_collection_rejects_a_collection_made_before_the_merge(description, problem):
    client = FakeMilvus(description)
    with pytest.raises(ValueError, match=problem):
        embedding_config.ensure_collection(client, "c")
    assert ("load_collection", "c") not in client.calls


# Văn bản chunk và model

def test_chunk_content_puts_the_title_before_the_chunk():
    assert embedding_config.chunk_content("  Apache Kafka ", "a b c") == "Apache Kafka\n\na b c"
    assert embedding_config.chunk_content(None, "a b c") == "a b c"
    assert embedding_config.chunk_content("", "a b c") == "a b c"


def test_model_is_loaded_once_per_process_with_a_token_limit(fake_models):
    model = embedding_config.get_embedding_model()
    assert embedding_config.get_embedding_model(embedding_config.EMBEDDING_MODEL) is model
    assert [created.name for created in fake_models] == ["BAAI/bge-m3"]
    assert model.max_seq_length == embedding_config.EMBEDDING_MAX_TOKENS == 512


def test_embed_texts_asks_for_normalized_float32_vectors(fake_models):
    vectors = embedding_config.embed_texts(("ab", "abc"), batch_size=4)
    assert vectors.dtype == np.float32 and vectors.tolist() == [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    [(texts, kwargs)] = fake_models[0].calls
    assert texts == ["ab", "abc"]
    assert kwargs["batch_size"] == 4 and kwargs["normalize_embeddings"] is True


# Ba phần dùng chung cấu hình

def test_streaming_encoder_embeds_like_the_batch_branch(monkeypatch):
    calls, threads = [], []
    monkeypatch.setattr(embedding_config, "embed_texts",
                        lambda texts, batch_size: calls.append((texts, batch_size)) or "vectors")
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(set_num_threads=threads.append))
    monkeypatch.setattr(encoder, "_threads", 0)
    monkeypatch.setattr(encoder, "embed_threads", lambda: 3)
    contents = encoder.chunk_texts(["Apache Kafka", ""], ["a b", "c"])
    assert contents == ["Apache Kafka\n\na b", "c"]
    assert encoder.encode(contents) == "vectors" and encoder.encode(contents, 2) == "vectors"
    assert calls == [(contents, config.ENCODER_BATCH), (contents, 2)]
    assert threads == [3]  # chỉ đặt lại khi số luồng đổi
    with pytest.raises(ValueError):
        encoder.chunk_texts(["a"], [])


def test_silver_rows_have_the_shared_fields_and_fit_the_content_field():
    frame = pd.DataFrame({
        "chunk_id": ["7:9:0", "7:9:1"], "article_id": np.array([7, 7], dtype=np.int64),
        "revision_id": np.array([9, 9], dtype=np.int64), "chunk_idx": np.array([0, 1], dtype=np.int32),
        "shard_id": np.array([0, 0], dtype=np.int32), "source": [embedding_config.SOURCE_STREAM] * 2,
    })
    long_content = "Tiêu đề\n\n" + "ữ" * 30_000  # khoảng 90 000 byte UTF-8, dài hơn giới hạn của trường content
    vectors = np.ones((2, embedding_config.EMBEDDING_DIM), dtype=np.float32)
    rows = milvus_rows(frame, ["Apache Kafka\n\na b", long_content], vectors)
    assert all(set(row) == set(embedding_config.MILVUS_FIELDS) for row in rows)
    assert [row["chunk_index"] for row in rows] == [0, 1]
    assert all(type(row[key]) is int for row in rows for key in ("article_id", "revision_id", "chunk_index", "shard_id"))
    assert rows[0]["content"] == "Apache Kafka\n\na b"
    assert len(rows[1]["content"].encode("utf-8")) <= embedding_config.CONTENT_MAX_BYTES
    assert long_content.startswith(rows[1]["content"])


def test_online_search_reads_the_shared_collection_and_fields():
    from online.retrieval import OnlineRetrieval

    class FakeSearch:
        def search(self, **kwargs):
            self.kwargs = kwargs
            entity = {"article_id": 7, "revision_id": 9, "chunk_index": 1, "content": "Apache Kafka\n\na b"}
            return [[{"id": "7:9:1", "distance": 0.9, "entity": entity}]]

    class FakeEmbeddings:
        def embed_query(self, query):
            return [0.0] * embedding_config.EMBEDDING_DIM

    client = FakeSearch()
    [[document]] = OnlineRetrieval(client=client, embeddings=FakeEmbeddings()).semantic_search(["Kafka là gì?"])
    fields = {field.name for field in embedding_config.build_collection_schema().fields}
    assert client.kwargs["collection_name"] == embedding_config.MILVUS_COLLECTION
    assert client.kwargs["search_params"]["metric_type"] == embedding_config.MILVUS_METRIC
    assert client.kwargs["anns_field"] in fields and set(client.kwargs["output_fields"]) <= fields
    assert document.metadata["chunk_id"] == "7:9:1" and document.page_content == "Apache Kafka\n\na b"
