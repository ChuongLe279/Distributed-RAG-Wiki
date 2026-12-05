## 1. Chia CPU và RAM theo máy

Bước này không bắt buộc, nhưng giúp embed nhanh hơn. Script đọc `docker info` rồi ghi `.env`. Nếu Docker thiếu RAM, script in hướng dẫn sửa `.wslconfig`.

```powershell
python src/scripts/autotune.py
```

## 2. Build và bật stack

Lần đầu build mất khoảng 20 phút.

```powershell
docker compose -p pr10-fix up -d --build
```

```powershell
docker compose -p pr10-fix ps -a
```

## 3. Tải trước model bge-m3

Model nặng khoảng 2,2 GB và chỉ cần tải một lần. Volume `hf-cache` giữ model cho các lần sau.

```powershell
docker compose -p pr10-fix exec app python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', ignore_patterns=['onnx/*', 'imgs/*'])"
```

## 4. Chạy ba job

Ba job đều chạy liên tục, nên mở mỗi job trong một terminal riêng.

Workers đọc Kafka rồi ghi Bronze:

```powershell
docker compose -p pr10-fix exec app python -m workers.article_workers
```

Silver làm sạch, chia chunk, embed rồi ghi Milvus:

```powershell
docker compose -p pr10-fix exec app python -m medallion.silver_pyspark
```

Aggregator gộp vào Gold mỗi 10 phút:

```powershell
docker compose -p pr10-fix exec app python -m aggregate.storage_aggregator --interval-minutes 10
```

## 5. Đẩy dữ liệu vào Kafka

Chọn một trong hai cách.

Replay 22 message mẫu, dùng khi test:

```powershell
docker compose -p pr10-fix exec producer python -m producer.wiki_kafka_producer --replay tests/fixtures/replay_sample.jsonl
```

Lấy dữ liệu live từ Wikipedia. Wikipedia yêu cầu một email liên hệ trong `WIKI_CONTACT`:

```powershell
docker compose -p pr10-fix exec -e WIKI_CONTACT=<your-email> producer python -m producer.wiki_kafka_producer --live --max-messages 20
```

## 6. Theo dõi

- Spark UI: http://localhost:8080
- MinIO console: http://localhost:9001. Các bảng Delta nằm trong bucket `lakehouse`.

## 7. Gộp dữ liệu batch

Chạy `src/scripts/prefilling.sh` trước. Sau đó chạy aggregator một lần, với `BATCH_ARTICLE_PATH` và `BATCH_CHUNK_PATH` trỏ tới hai bảng batch:

```powershell
docker compose -p pr10-fix exec -e BATCH_ARTICLE_PATH=/opt/app/data/processed/delta/articles -e BATCH_CHUNK_PATH=/opt/app/data/processed/delta/chunks app python -m aggregate.storage_aggregator --once
```

## 8. Dừng

Lệnh này dừng stack nhưng vẫn giữ dữ liệu:

```powershell
docker compose -p pr10-fix stop
```

Lệnh này xoá luôn dữ liệu, kể cả model đã tải:

```powershell
docker compose -p pr10-fix down -v
```
