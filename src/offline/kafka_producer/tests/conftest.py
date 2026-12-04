import uuid

import pytest

from common import config


@pytest.fixture(scope="session")
def spark():
    """SparkSession dùng chung cho các test tích hợp; chia core như job Silver để Silver embed đủ luồng."""
    from common.spark import get_spark

    session = get_spark("pytest", cores=config.SILVER_CORES, task_cpus=config.SILVER_CORES)
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture
def stream_env(monkeypatch):
    """Tạo topic Kafka, đường dẫn Delta và collection Milvus riêng cho mỗi test, để test không đụng dữ liệu thật."""
    from confluent_kafka.admin import AdminClient, NewTopic

    suffix = uuid.uuid4().hex[:8]
    topics = {
        "TOPIC_NEW": f"test_new_{suffix}",
        "TOPIC_UPDATED": f"test_updated_{suffix}",
        "TOPIC_DLQ": f"test_dlq_{suffix}",
    }
    admin = AdminClient({"bootstrap.servers": config.KAFKA_BOOTSTRAP})
    for future in admin.create_topics([NewTopic(name, num_partitions=3, replication_factor=1) for name in topics.values()]).values():
        future.result(timeout=30)
    root = f"{config.DELTA_ROOT}/_test/{suffix}"
    paths = {
        "BRONZE_PATH": f"{root}/bronze/articles",
        "SILVER_ARTICLE_PATH": f"{root}/silver/full_article",
        "SILVER_CHUNK_PATH": f"{root}/silver/chunks",
        "GOLD_ARTICLE_PATH": f"{root}/gold/full_article",
        "GOLD_CHUNK_PATH": f"{root}/gold/chunks",
        "CHECKPOINT_ROOT": f"{root}/_checkpoints",
        "MILVUS_COLLECTION": f"test_passages_{suffix}",
    }
    for attribute, value in {**topics, **paths}.items():
        monkeypatch.setattr(config, attribute, value)
    paths["SILVER_STATE_PATH"] = f"{root}/silver/_article_state"
    monkeypatch.setattr(config, "SILVER_STATE_PATH", paths["SILVER_STATE_PATH"])
    yield {**topics, **paths, "suffix": suffix}
    from common.milvus_store import get_client

    client = get_client()
    if client.has_collection(paths["MILVUS_COLLECTION"]):
        client.drop_collection(paths["MILVUS_COLLECTION"])
    for future in admin.delete_topics(list(topics.values())).values():
        future.result(timeout=30)
