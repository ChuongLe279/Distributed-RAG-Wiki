"""Read a Wikipedia event from Kafka and index its revision for the demo."""
import json
import os
import time
from uuid import uuid4

from confluent_kafka import Consumer
from common import config
from common.milvus_store import truncate_utf8, upsert_rows
from common.schemas import make_chunk_id, validate_message
from common.wikitext import KIND_OK, classify_and_clean, split_chunks
from embedding_config import (MILVUS_COLLECTION, MILVUS_METRIC, SOURCE_STREAM,
                              chunk_content, embed_texts, ensure_collection, shard_id)


def receive(retained=False, event_type="NEW"):
    topic = config.TOPIC_UPDATED if event_type == "UPDATED" else config.TOPIC_NEW
    consumer = Consumer({
        "bootstrap.servers": os.getenv("DEMO_KAFKA_BOOTSTRAP", "localhost:29092"),
        "group.id": f"wiki-ui-{uuid4()}",
        "auto.offset.reset": "earliest" if retained else "latest",
        "enable.auto.commit": False,
    })
    skipped = 0
    try:
        consumer.subscribe([topic])
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            record = consumer.poll(1)
            if record is None:
                continue
            if record.error():
                raise RuntimeError(str(record.error()))
            msg = json.loads(record.value())
            if validate_message(msg) or msg["event_type"] != event_type or (retained and msg["source"] != "eventstreams"):
                skipped += 1
                continue
            kind, clean = classify_and_clean(msg["title"], msg["raw_wikitext"])
            if kind == KIND_OK:
                return msg, clean, skipped
            skipped += 1
        return None, "", skipped
    finally:
        consumer.close()


def index_article(client, msg, clean):
    article, revision = msg["article_id"], msg["revision_id"]
    passages = split_chunks(clean, config.CHUNK_WORDS)
    name = ensure_collection(client, MILVUS_COLLECTION)
    for start in range(0, len(passages), 16):
        texts = [truncate_utf8(chunk_content(msg["title"], p)) for p in passages[start:start + 16]]
        vectors = embed_texts(texts)
        rows = [{"article_id": article, "revision_id": revision, "chunk_index": i,
                 "chunk_id": make_chunk_id(article, revision, i), "shard_id": shard_id(article),
                 "source": SOURCE_STREAM, "content": text, "embedding": vector}
                for i, (text, vector) in enumerate(zip(texts, vectors), start)]
        upsert_rows(client, rows, name)
    return len(passages)


def ask(retrieval, question, article, revision):
    hits = retrieval.vector_store.search(
        collection_name=MILVUS_COLLECTION, data=embed_texts([question]).tolist(), anns_field="embedding",
        filter=f"article_id == {article} and revision_id == {revision}",
        limit=retrieval.top_k, search_params={"metric_type": MILVUS_METRIC},
        consistency_level="Strong", output_fields=["chunk_id", "content"],
    )[0]
    sources = [dict(hit["entity"]) for hit in hits]
    if not sources:
        raise ValueError("Không tìm thấy chunk của phiên bản này trong Milvus.")
    context = "\n\n".join(row["content"] for row in sources)
    answer = retrieval.gemini_answering(retrieval.answer_template.format(question=question, context=context))
    return {"answer": answer, "sources": sources}
