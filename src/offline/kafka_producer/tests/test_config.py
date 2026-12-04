import importlib

import pytest

import embedding_config
from common import config
from common.schemas import make_chunk_id


@pytest.fixture
def reload_config(monkeypatch):
    """Đặt biến môi trường rồi nạp lại cấu hình. embedding_config được nạp lại trước vì config lấy giá trị từ nó."""
    def _reload(**env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        importlib.reload(embedding_config)
        return importlib.reload(config)
    yield _reload
    monkeypatch.undo()
    importlib.reload(embedding_config)
    importlib.reload(config)


def test_defaults(reload_config, monkeypatch):
    for name in ["KAFKA_BOOTSTRAP", "DELTA_ROOT", "MILVUS_URI", "MILVUS_COLLECTION", "TOPIC_NEW", "CHUNK_WORDS",
                 "SHARD_RANGE_SIZE"]:
        monkeypatch.delenv(name, raising=False)
    cfg = reload_config()
    assert cfg.KAFKA_BOOTSTRAP == "kafka:9092"
    assert (cfg.TOPIC_NEW, cfg.TOPIC_UPDATED, cfg.TOPIC_DLQ) == ("new_article", "updated_article", "article_dlq")
    assert cfg.BRONZE_PATH == "s3a://lakehouse/bronze/articles"
    assert cfg.SILVER_ARTICLE_PATH == "s3a://lakehouse/silver/full_article"
    assert cfg.SILVER_CHUNK_PATH == "s3a://lakehouse/silver/chunks"
    assert cfg.GOLD_ARTICLE_PATH == "s3a://lakehouse/gold/full_article"
    assert cfg.GOLD_CHUNK_PATH == "s3a://lakehouse/gold/chunks"
    assert (cfg.MILVUS_URI, cfg.MILVUS_COLLECTION) == ("http://milvus:19530", "wiki_chunks_v2")
    assert (cfg.SHARD_RANGE_SIZE, cfg.CHUNK_WORDS, cfg.ENCODER_BATCH) == (10_000_000, 200, 8)


def test_streaming_uses_the_shared_model_collection_and_chunking():
    """Collection, cách chia chunk và shard của streaming lấy từ cùng module với batch và online."""
    assert config.MILVUS_COLLECTION == embedding_config.MILVUS_COLLECTION
    assert config.CHUNK_WORDS == embedding_config.CHUNK_WORDS
    assert config.SHARD_RANGE_SIZE == embedding_config.SHARD_RANGE_SIZE
    assert config.shard_id is embedding_config.shard_id
    assert (embedding_config.EMBEDDING_MODEL, embedding_config.EMBEDDING_DIM) == ("BAAI/bge-m3", 1024)


def test_env_override_and_derived_paths(reload_config):
    cfg = reload_config(DELTA_ROOT="s3a://other/", CHUNK_WORDS="50", TOPIC_NEW="t_new")
    assert cfg.BRONZE_PATH == "s3a://other/bronze/articles"
    assert cfg.CHUNK_WORDS == 50
    assert cfg.TOPIC_NEW == "t_new"


def test_collection_and_shard_size_change_for_every_part(reload_config):
    """MILVUS_COLLECTION và SHARD_RANGE_SIZE đọc ở embedding_config, nên batch, streaming và online cùng đổi theo."""
    cfg = reload_config(MILVUS_COLLECTION="wiki_chunks_test", SHARD_RANGE_SIZE="1000")
    assert embedding_config.MILVUS_COLLECTION == cfg.MILVUS_COLLECTION == "wiki_chunks_test"
    assert embedding_config.SHARD_RANGE_SIZE == cfg.SHARD_RANGE_SIZE == 1000
    assert cfg.shard_id(2500) == 2


def test_invalid_shared_integer_is_rejected(reload_config):
    with pytest.raises(ValueError, match="SHARD_RANGE_SIZE"):
        reload_config(SHARD_RANGE_SIZE="ten")


def test_invalid_integer_is_rejected(reload_config):
    with pytest.raises(ValueError, match="CHUNK_WORDS"):
        reload_config(CHUNK_WORDS="abc")


def test_shard_id_by_range():
    assert config.shard_id(1001) == 0
    assert config.shard_id(9_999_999) == 0
    assert config.shard_id(10_000_000) == 1
    assert config.shard_id(25_000_007) == 2


def test_chunk_id_is_deterministic():
    assert make_chunk_id(1001, 5017, 3) == "1001:5017:3"
    assert make_chunk_id(1001, 5017, 3) == make_chunk_id(1001, 5017, 3)
