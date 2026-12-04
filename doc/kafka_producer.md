# Nhánh streaming: Kafka → Bronze → Silver → Gold

Nhánh streaming đưa bài Wikipedia mới và bài vừa được sửa vào cùng kho dữ liệu với nhánh batch:

```
Wikipedia → producer → Kafka (new_article, updated_article)
                          → workers → Bronze → Silver → Milvus (collection dùng chung)
                                                 └→ aggregator → Gold ← bảng Delta của nhánh batch
```

- **producer** nghe Wikimedia EventStreams (hoặc đọc file mẫu) và gửi mỗi revision thành một message Kafka.
- **workers** (Spark Structured Streaming) ghi nguyên văn message hợp lệ vào bảng Bronze và gửi message lỗi sang topic `article_dlq`.
- **Silver** lấy revision mới nhất của mỗi bài, loại redirect và trang định hướng, làm sạch wikitext, chia chunk, embed rồi ghi vào Milvus, sau đó xoá vector và chunk của revision cũ.
- **aggregator** gộp Silver với bảng Delta của nhánh batch vào Gold (mỗi bài giữ revision mới nhất), xoá vector cũ trên Milvus, rồi chạy OPTIMIZE, VACUUM cho Delta và compaction cho Milvus.

## Model và collection dùng chung

Batch (`src/offline`), streaming (`src/offline/kafka_producer`) và online (`src/online`) cùng đọc `src/embedding_config.py`, nên câu hỏi ở phần online tìm được chunk của cả hai nhánh:

| Hạng mục | Giá trị |
|---|---|
| Model | `BAAI/bge-m3` chạy qua sentence-transformers: vector 1024 chiều, chuẩn hoá L2; văn bản dài hơn 512 token bị cắt bớt |
| Chunk | 200 từ liên tiếp. Văn bản đem embed và lưu vào Milvus có dạng `title\n\nchunk` |
| Collection | `wiki_chunks_v2` (đổi bằng biến `MILVUS_COLLECTION`), index `AUTOINDEX` với metric `COSINE` |

Các trường của collection:

| Trường | Kiểu | Ghi chú |
|---|---|---|
| `chunk_id` | VARCHAR, khoá chính | `article_id:revision_id:chunk_index`. ID cố định nên ghi lại không sinh dòng trùng |
| `article_id`, `revision_id`, `chunk_index` | INT64 | |
| `shard_id` | INT32 | `article_id // SHARD_RANGE_SIZE` |
| `source` | VARCHAR | `batch` hoặc `stream` |
| `content` | VARCHAR | văn bản của chunk; Milvus tự tính vector BM25 từ trường này và lưu vào `content_sparse` |
| `embedding` | FLOAT_VECTOR(1024) | |

Silver ghi bản mới (upsert theo `chunk_id`) xong mới xoá bản cũ (`revision_id < R`, với R là revision vừa ghi), nên bài không lúc nào biến mất khỏi kết quả tìm kiếm. Lệnh xoá áp dụng cho vector của cả hai nhánh.

Collection tạo trước khi gộp hai nhánh không qua được bước kiểm tra schema, xem mục [Chuyển từ bản cũ](#chuyển-từ-bản-cũ).

## Cấu trúc

Code nằm trong `src/offline/kafka_producer/`:

| File | Vai trò |
|---|---|
| `producer/wiki_kafka_producer.py` | Producer, gồm chế độ `--replay` và `--live`. |
| `workers/article_workers.py` | Hai worker đọc `new_article` và `updated_article`, ghi Bronze, gửi message lỗi sang `article_dlq`. |
| `medallion/bronze_ingestion.py` | Bảng Bronze: lưu nguyên văn message, chỉ ghi thêm. |
| `medallion/silver_pyspark.py` | Job Silver. |
| `aggregate/storage_aggregator.py` | Aggregator: ghi Gold, bảo trì Delta và Milvus, xuất shard. |
| `common/config.py` | Cấu hình đọc từ biến môi trường: Kafka, đường dẫn Delta, Milvus, `WIKI_*`. |
| `common/schemas.py` | Định dạng message Kafka (`validate_message`) và cột của các bảng Delta. |
| `common/wikitext.py` | Làm sạch wikitext, nhận diện redirect và trang định hướng, chia chunk. |
| `common/encoder.py`, `common/milvus_store.py`, `common/deletes.py` | Embed, ghi Milvus, xoá revision cũ. |
| `tests/` | Unit test và test tích hợp (đánh dấu `integration`). |
| `tests/fixtures/replay_sample.jsonl` | 22 message mẫu của 20 bài (nội dung tự viết), có trang redirect, trang định hướng, bài có bảng và infobox, và một bài được sửa 2 lần. Tạo lại bằng `docker compose exec producer python tests/fixtures/make_replay_sample.py`. |

File chạy nằm ở root của repo:

| File | Vai trò |
|---|---|
| `docker-compose.yml` | Toàn bộ stack: Kafka, MinIO, etcd, Milvus, Spark (master, worker) và hai container Python `producer`, `app`. |
| `docker/Dockerfile` | Image chung cho Spark và `app`: Python 3.11, Java 17, Spark 4.2.0 và thư viện trong `requirement.txt`. |
| `docker/producer.Dockerfile` | Image nhỏ cho producer, chỉ cài `confluent-kafka`, `requests`, `pytest`. |
| `docker/spark-defaults.conf` | Cấu hình Spark: Delta, Kafka, MinIO (S3A). |
| `milvus.yaml` | Cấu hình Milvus. |
| `src/scripts/autotune.py` | Chia CPU và RAM của Docker cho stack, ghi kết quả vào `.env`. |

## Định dạng message

Mỗi message là một JSON object, gửi vào topic `new_article` (khi `event_type` là `NEW`) hoặc `updated_article` (khi là `UPDATED`). Key của message là `article_id`, nên mọi revision của một bài vào cùng một partition và giữ đúng thứ tự.

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `article_id` | int | page_id trên Wikipedia |
| `revision_id` | int | rev_id của revision này |
| `title` | string | tiêu đề bài, không rỗng |
| `raw_wikitext` | string | nội dung wikitext gốc, tương ứng cột `content` của nhánh batch trước khi làm sạch |
| `event_type` | string | `NEW` hoặc `UPDATED` |
| `event_time` | string | thời điểm ISO-8601 có múi giờ, ví dụ `2026-01-05T08:00:00Z` |
| `source` | string | `eventstreams` (live) hoặc `replay` |

Producer và worker cùng kiểm tra message bằng `validate_message` trong `common/schemas.py`. Muốn thêm, bớt hay đổi tên trường thì sửa ở đó.

Worker gửi message lỗi (JSON hỏng, thiếu trường, sai kiểu...) sang topic `article_dlq`. Mỗi message trong DLQ là một JSON gồm `reason`, `raw_value`, `source_topic`, `source_partition`, `source_offset` và `failed_at`.

Producer bỏ qua và ghi log các message lớn hơn 8 MB (`KAFKA_MAX_MESSAGE_BYTES`).

## Chạy

Mọi lệnh dưới đây chạy ở root của repo.

1. Chia CPU và RAM của Docker cho stack. Script đọc `docker info`, tính số core cho từng job Spark, số luồng embed và `mem_limit` của từng container, rồi ghi vào `.env` ở root của repo. Compose tự đọc file này:

   ```bash
   python src/scripts/autotune.py
   ```

   Đổi CPU hoặc RAM cấp cho Docker thì chạy lại lệnh này. Chi tiết xem mục [Chia CPU và RAM theo máy](#chia-cpu-và-ram-theo-máy).

2. Khởi động stack. Lần đầu phải build image (tải torch, Spark...), mất vài phút:

   ```bash
   docker compose up -d --build
   ```

3. Kiểm tra: `kafka` và `milvus` phải `healthy`, `kafka-init` và `minio-init` phải `Exited (0)`:

   ```bash
   docker compose ps -a
   ```

4. Tải trước model BGE-M3 (khoảng 2,3 GB) vào volume `hf-cache`, volume mà `app` và `spark-worker` dùng chung. Nếu bỏ qua bước này, micro-batch Silver đầu tiên phải tự tải model nên chạy rất lâu:

   ```bash
   docker compose exec app python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', ignore_patterns=['onnx/*', 'imgs/*'])"
   ```

### Chạy các job

Driver của mỗi job chạy trong container `app`, còn phần tính toán chạy trên `spark-worker`. Các lệnh dưới đây chạy liên tục, nên mở mỗi lệnh ở một terminal riêng:

```bash
docker compose exec app python -m workers.article_workers
```

```bash
docker compose exec app python -m medallion.silver_pyspark
```

```bash
docker compose exec app python -m aggregate.storage_aggregator --interval-minutes 10
```

Thêm `--once` để job xử lý hết dữ liệu đang có rồi thoát. Spark UI mở ở `http://localhost:8080`.

### Chế độ replay

Đẩy file mẫu vào Kafka (mode này không cần mạng):

```bash
docker compose exec producer python -m producer.wiki_kafka_producer --replay tests/fixtures/replay_sample.jsonl
```

Thêm `--delay 0.5` để nghỉ 0,5 giây giữa các message, mô phỏng luồng sự kiện.

### Chế độ live

"Nghe" Wikimedia EventStreams (`mediawiki.page-create`, `mediawiki.revision-create`), chỉ giữ bài trên Wikipedia English, thuộc namespace 0 (bài viết chính) và không phải do bot sửa, rồi lấy wikitext qua API Wikipedia.

Wikimedia yêu cầu `User-Agent` có thông tin liên hệ, nên phải đặt `WIKI_CONTACT` là email hoặc URL của user:

```bash
docker compose exec -e WIKI_CONTACT=you@example.org producer python -m producer.wiki_kafka_producer --live --max-messages 20
```

Tuỳ chọn:
- `--max-messages N`: dừng sau khi gửi đủ N message.
- `--duration S`: dừng sau S giây.
- `--bootstrap HOST:PORT`: dùng Kafka khác thay cho `KAFKA_BOOTSTRAP`.
- Biến môi trường `WIKI_API_RATE`: số lần gọi API tối đa mỗi giây, mặc định là 1.

### Đọc lại message trong Kafka

Để xem producer đã gửi gì:

```bash
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server kafka:9092 --topic new_article --from-beginning --property print.key=true --max-messages 3
```

Đổi `new_article` thành `updated_article` để xem bài được sửa, hoặc `article_dlq` để xem message lỗi. Từ máy host, Kafka mở ở `localhost:29092`.

### Gộp dữ liệu của nhánh batch

Nhánh batch (`src/scripts/prefilling.sh`) chạy trên máy host: bảng Delta ghi vào `data/processed/delta/`, vector ghi vào Milvus của stack qua `localhost:19530`. Vì vậy phải bật Milvus trước:

```bash
docker compose up -d milvus
```

```bash
bash src/scripts/prefilling.sh
```

Aggregator chỉ đọc bảng batch khi có `BATCH_ARTICLE_PATH` và `BATCH_CHUNK_PATH`. Repo được mount vào `/opt/app` trong cả `app` lẫn `spark-worker`, nên có thể trỏ thẳng vào thư mục đó:

```bash
docker compose exec -e BATCH_ARTICLE_PATH=/opt/app/data/processed/delta/articles -e BATCH_CHUNK_PATH=/opt/app/data/processed/delta/chunks app python -m aggregate.storage_aggregator --once
```

### Xuất một shard

Ghi `full_article`, `chunks` (lấy từ Gold) và `vectors` (lấy từ Milvus) của một shard ra Parquet:

```bash
docker compose exec app python -m aggregate.storage_aggregator --export-shard 0 --out s3a://lakehouse/export/shard_0
```

## Cấu hình

Các biến môi trường hay dùng (giá trị mặc định nằm trong `common/config.py` và `src/embedding_config.py`):

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `KAFKA_BOOTSTRAP` | `kafka:9092` | Địa chỉ Kafka |
| `DELTA_ROOT` | `s3a://lakehouse` | Thư mục gốc của Bronze, Silver, Gold và checkpoint |
| `MILVUS_URI` | `http://milvus:19530` | Địa chỉ Milvus |
| `MILVUS_COLLECTION` | `wiki_chunks_v2` | Collection dùng chung của batch, streaming và online |
| `SHARD_RANGE_SIZE` | `10000000` | Số `article_id` liên tiếp trong một shard |
| `CHUNK_WORDS` | `200` | Số từ mỗi chunk. Đổi giá trị này thì chunk streaming sẽ dài khác chunk batch |
| `ENCODER_BATCH` | `8` | Số chunk embed mỗi lượt. Lô lớn tốn RAM hơn mà trên CPU không nhanh hơn |
| `SILVER_CORES`, `WORKERS_CORES`, `AGGREGATOR_CORES` | `2`, `1`, `1` | Số core Spark của job Silver, workers và aggregator; `autotune.py` ghi vào `.env` |
| `EMBED_THREADS` | `1` (compose: `2`) | Số luồng embed khi encoder chạy ngoài task Spark. Trong task Spark, số luồng bằng số CPU Spark cấp cho task |
| `BATCH_ARTICLE_PATH`, `BATCH_CHUNK_PATH` | trống | Bảng Delta của nhánh batch mà aggregator gộp vào Gold |
| `BATCH_COLUMN_MAP` | `{}` | Đổi tên cột của bảng batch, dạng JSON |
| `VACUUM_RETENTION_HOURS` | `168` | Thời gian giữ file cũ khi VACUUM Gold |
| `WIKI_CONTACT`, `WIKI_API_RATE` | trống, `1.0` | Dùng cho chế độ `--live` |

## Chia CPU và RAM theo máy

`src/scripts/autotune.py` đọc số CPU và RAM của Docker bằng `docker info` (`NCPU`, `MemTotal`). Trên Windows, đó là CPU và RAM của VM WSL 2 chứ không phải của cả máy. Script tính cấu hình cho ba job chạy song song, in giá trị đã chọn kèm lý do, rồi ghi vào `.env` ở root của repo. Script chỉ dùng thư viện chuẩn của Python, nên chạy được trên Windows, macOS và Linux mà không cần cài thêm gì:

```bash
python src/scripts/autotune.py
```

Các tuỳ chọn:
- `--dry-run`: chỉ in kết quả, không ghi `.env`.
- `--cpus N --mem-gib X`: không đọc `docker info`, tính cho máy có N CPU và X GiB RAM, ví dụ `python src/scripts/autotune.py --cpus 8 --mem-gib 7.7 --dry-run`.
- `--env-file PATH`: ghi vào file khác thay cho `.env`.

Script chỉ sửa các khoá của mình, nằm giữa hai dòng `# >>> autotune` và `# <<< autotune`. Khoá khác trong `.env` (ví dụ `WIKI_CONTACT`) được giữ nguyên. Nếu không có `.env`, compose dùng giá trị mặc định ghi sau `:-` trong `docker-compose.yml`, tức cấu hình cũ cho máy 4 core. Biến môi trường đặt sẵn trong shell được compose ưu tiên hơn `.env`. Sau khi chạy script, `docker compose up -d` sẽ tạo lại các container có cấu hình thay đổi.

Cách tính:

| Khoá | Cách tính | VM 8 CPU, 23,5 GiB | VM 8 CPU, 11,7 GiB | VM 4 CPU, 7,7 GiB |
|---|---|---|---|---|
| `SILVER_CORES`, `EMBED_THREADS` | Số CPU, trừ 1 core cho workers, 1 core cho aggregator, và cứ 8 CPU thì trừ thêm 1 cho Kafka, Milvus và các driver | 5 | 5 | 2 |
| `WORKERS_CORES`, `AGGREGATOR_CORES` | 1 | 1 | 1 | 1 |
| `SPARK_WORKER_CORES` | Tổng của ba job, cộng 1 core dư cho job chạy tay như `--export-shard` | 8 | 8 | 5 |
| `SPARK_WORKER_MEMORY` | 600m JVM cho mỗi executor (ba job và job chạy tay) | 2500m | 2500m | 2500m |
| `ENCODER_BATCH` | 8 | 8 | 8 | 8 |
| `APP_MEM_LIMIT`, `SPARK_WORKER_MEM_LIMIT` | Đỉnh đo được nhân 1,3 | 5120m, 7680m | 5120m, 7680m | 5120m, 7680m |
| `MILVUS_MEM_LIMIT` | Phần RAM còn lại khi các container khác ở đỉnh, trong khoảng 1792m đến 8192m | 8192m | 1792m | 1792m |
| `mem_limit` các container khác | Giữ như cũ | | | |

Cột đầu tiên là máy 32 GB đang dùng. Hai cột sau ứng với máy 16 GB: đã đặt `memory=12GB` trong `.wslconfig`, và để WSL mặc định (Docker chỉ được nửa RAM). Với cột cuối, script in cảnh báo thiếu RAM (xem bên dưới).

Silver chạy thành một executor `SILVER_CORES` core, với `spark.task.cpus` cũng bằng `SILVER_CORES`. Mỗi lúc executor chỉ chạy một task, nên chỉ nạp một bản bge-m3 (khoảng 2,2 GB). `common/encoder.py` lấy số luồng torch từ số CPU mà Spark cấp cho task (`TaskContext.cpus()`). Khi chạy ngoài Spark, encoder dùng `EMBED_THREADS`, không đặt thì dùng 1 luồng. Workers và aggregator mỗi job một core như trước.

Nếu RAM của Docker không đủ cho ba job, script in cảnh báo. Mức RAM cần là tổng bộ nhớ không thu hồi được (bộ nhớ ẩn danh) của từng container lúc cao nhất, khoảng 10,3 GiB, cộng 1 GiB cho chính VM. Trên Windows, cảnh báo hướng dẫn mở `%UserProfile%\.wslconfig` và đặt:

```ini
[wsl2]
memory=12GB
swap=8GB
```

rồi chạy `wsl --shutdown`, mở lại Docker Desktop và chạy lại script. Script không tự sửa `.wslconfig` hay cài đặt của Docker. Với `memory=12GB`, VM có khoảng 11,7 GiB, vừa đủ: page cache sẽ bị thu hồi thường xuyên, còn swap đỡ cho trường hợp một container vượt đỉnh đã đo. Trên máy 16 GB, Windows còn khoảng 4 GB.

### Kết quả đo

Đo trên VM 8 CPU, 23,5 GiB (máy 32 GB). Workers, Silver và aggregator (lặp mỗi 30 giây) chạy song song. Dữ liệu là 60 bài tự sinh, tổng cộng 334 chunk, trung bình khoảng 258 token mỗi chunk. Tốc độ là số chunk chia cho thời gian của stage embed và ghi Milvus, lấy từ Spark UI của driver Silver. Đỉnh RAM lấy theo `docker stats`, số trong ngoặc là bộ nhớ ẩn danh.

| | Trước (Silver 1 core, 2 luồng) | Sau (Silver 5 core) | Silver 6 core |
|---|---|---|---|
| Stage embed | 278,8 s | 158,8 s | 153,6 s |
| Tốc độ | 1,20 chunk/s | 2,10 chunk/s | 2,17 chunk/s |
| CPU của `spark-worker` khi embed (trung vị) | 287% | 562% | |
| Đỉnh `spark-worker` | 5,19 GiB | 4,70 GiB (4,31) | 4,56 GiB (4,19) |
| Đỉnh `app` | 4,64 GiB | 3,83 GiB (3,75) | 3,85 GiB (3,78) |
| Đỉnh cả stack | 10,7 GiB | 9,5 GiB | 9,4 GiB |

Mỗi cấu hình chỉ đo một lần. 6 core nhanh hơn 5 core khoảng 3%, ngang mức chênh giữa hai lần đo riêng bge-m3 ở 6 luồng (2,65 và 2,72 chunk/s), nên script chừa 1 CPU cho Kafka, Milvus và các driver. Đỉnh RAM sau khi đổi thấp hơn, nhưng lần đo trước kéo dài hơn (aggregator chạy 7 lượt, so với 4 lượt), nên chưa thể kết luận thay đổi này làm giảm RAM.

Đo riêng bge-m3 trong container, khi không có job nào khác chạy (96 chunk):

| Luồng | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| chunk/s, lô 8 | 1,24 | 1,84 | 2,37 | 2,65 | 2,65-2,72 | 2,28 | 2,26 |

Với 6 luồng, lô 16 đạt 2,32 chunk/s và lô 32 đạt 2,34 chunk/s, đều chậm hơn lô 8, lại tốn thêm 200-460 MiB. Lô 4 đạt 2,88 chunk/s, nhanh hơn lô 8 khoảng 6%, nhưng mới đo một lần nên chưa đủ để đổi mặc định. Vì vậy `ENCODER_BATCH` vẫn để 8. Mỗi luồng thêm làm tiến trình embed tốn thêm khoảng 12 MiB.

## Bộ nhớ

Bảng dưới ghi mức dùng cao nhất theo `docker stats`, đo trong ba kịch bản: test tích hợp, replay, và ba job ở mục "Chạy các job" cùng hoạt động, với aggregator chạy theo chu kỳ (BGE-M3, `ENCODER_BATCH=8`, dữ liệu mẫu nhỏ). `app` và `spark-worker` đạt đỉnh ở kịch bản cuối. Số trong ngoặc là bộ nhớ ẩn danh (anon) đọc từ cgroup; phần còn lại chủ yếu là page cache, kernel tự thu hồi được khi cần.

Cột `mem_limit` ghi giá trị mặc định khi không có `.env`. `autotune.py` tính lại giới hạn của `app`, `spark-worker` và `milvus` theo RAM của Docker.

| Container | `mem_limit` | Đỉnh đo được |
|---|---|---|
| `app` | 5120m | 3,7 GiB (3,6 GiB) |
| `spark-worker` | 7680m | 5,6 GiB (5,2 GiB) |
| `milvus` | 1792m | 0,2 GiB, khi mới có vài chục vector |
| `kafka` | 768m | 0,5 GiB |
| `minio` | 512m | 0,3 GiB |
| `spark-master` | 384m | 0,2 GiB |
| `etcd` | 256m | 50 MiB |
| `producer` | 512m | 12 MiB, ở chế độ replay |

- Driver của cả ba job đều chạy trong `app`. Với giới hạn cũ 2048m, kernel đã kill JVM của một driver vì hết bộ nhớ. Khi aggregator chạy theo chu kỳ, bộ nhớ của `app` còn tăng chậm sau mỗi lượt.
- Với giới hạn cũ 6144m, `spark-worker` không bị kill, nhưng docker stats báo 93% và cgroup chạm giới hạn gần 300 nghìn lần, tức kernel phải thu hồi bộ nhớ liên tục. Số trong bảng được đo sau khi đã nới giới hạn.
- Lúc cao nhất, cả stack dùng khoảng 10,3 GiB (bộ nhớ ẩn danh 9,6 GiB); tổng các `mem_limit` là 17,1 GiB. Khi chạy trên WSL 2, Docker Desktop mặc định chỉ được dùng một nửa RAM của máy, nên máy 16 GB (khoảng 8 GB cho Docker) không đủ để ba job chạy cùng lúc. `autotune.py` sẽ cảnh báo và hướng dẫn đặt `memory=12GB`, `swap=8GB` trong `.wslconfig` (xem mục [Chia CPU và RAM theo máy](#chia-cpu-và-ram-theo-máy)).
- RAM của Milvus tăng theo số chunk đã nạp. Ước tính mỗi chunk tốn khoảng 8 KB (vector 1024 chiều x 4 byte cùng đồ thị HNSW, trường `content`, vector BM25). Tính thêm khoảng 0,2 GiB nền và bộ nhớ tạm khi build index thì 1792m đủ cho khoảng 130 nghìn chunk. Nạp nhiều hơn thì phải tăng `mem_limit` của `milvus`.
- `producer` mới được đo ở chế độ replay; chế độ live chưa đo nên giới hạn vẫn để 512m.

`spark.python.factory.idleWorkerMaxPoolSize 1` trong `docker/spark-defaults.conf` chỉ cho mỗi executor giữ tối đa một tiến trình Python rảnh để dùng lại, nên executor không giữ nhiều bản model cùng lúc. File này được copy vào image, nên sửa xong phải build lại (`docker compose up -d --build`).

## Test

Unit test và test tích hợp chạy trong container `app`, vì chúng cần pyspark, numpy và mwparserfromhell mà image producer không cài:

```bash
docker compose exec app pytest -m "not integration" -q
```

Test tích hợp cần cả stack đang chạy và model BGE-M3. Mỗi test dùng topic Kafka, đường dẫn Delta (dưới `s3a://lakehouse/_test/`) và collection Milvus riêng; topic và collection bị xoá khi test chạy xong. Silver embed bằng CPU nên bộ test có thể mất hàng chục phút:

```bash
docker compose exec app pytest -m integration -q
```

Nếu chỉ cần test producer thì chạy ngay trong container producer:

```bash
docker compose exec producer pytest tests/test_producer.py -q
```

## Chuyển từ bản cũ

Trước khi gộp hai nhánh, streaming ghi vào collection `wiki_passages` (DPR, 768 chiều), còn phần online chạy một Milvus riêng bằng `compose.milvus.yaml` (dữ liệu ở `data/processed/vectorstore/`). Giờ chỉ còn Milvus trong `docker-compose.yml`:

- Vector streaming cũ được embed bằng DPR nên không dùng lại được. Cách gọn nhất là xoá dữ liệu của stack (Kafka, MinIO kể cả các bảng Delta, etcd, Milvus) rồi chạy lại từ đầu. Hai lệnh dưới đây vẫn giữ volume `hf-cache` chứa model đã tải:

  ```bash
  docker compose down
  ```

  ```bash
  docker volume rm distributed-rag-wiki_kafka-data distributed-rag-wiki_minio-data distributed-rag-wiki_etcd-data distributed-rag-wiki_milvus-data
  ```

- Chạy lại `src/scripts/prefilling.sh` để index dữ liệu batch vào Milvus mới. Thư mục `data/processed/vectorstore/` không còn được dùng.
- Nếu job báo collection "không theo schema chung", nghĩa là collection cùng tên được tạo từ trước khi gộp. Hãy xoá collection đó rồi index lại, hoặc đặt `MILVUS_COLLECTION` sang tên khác.

## Việc cần làm

- Kafka mặc định chỉ giữ message 7 ngày (`log.retention.hours=168`). Worker dừng lâu hơn thế thì message chưa đọc sẽ mất. Muốn giữ lâu hơn thì tăng `retention.ms` của topic.
- Chế độ `--live` mới được test bằng dữ liệu giả lập (SSE và API), chưa chạy với EventStreams thật.
- Khi mất kết nối, producer nối lại EventStreams bằng `Last-Event-ID`, nhưng vị trí này chỉ nằm trong bộ nhớ. Nếu khởi động lại tiến trình, producer nghe tiếp từ thời điểm hiện tại và bỏ lỡ các sự kiện trong lúc dừng.
- Nếu hàng đợi nội bộ của producer đầy (1000 sự kiện), sự kiện mới bị bỏ và ghi log.
- Revision bị xoá hoặc bị ẩn trước khi kịp tải nội dung thì bị bỏ qua.
- Phần online tìm theo từ khoá (TF-IDF) trên bảng Delta local của nhánh batch, nên chunk streaming chỉ tìm được qua Milvus (tìm theo vector). Trường BM25 `content_sparse` trong Milvus chưa được dùng.
- Hai nhánh làm sạch wikitext theo hai cách khác nhau (batch dùng `mwparserfromhell`, streaming dùng `common/wikitext.py`). Nếu cùng một revision có ở cả hai nhánh, Gold giữ bản streaming còn Milvus giữ bản được ghi sau cùng (vì trùng `chunk_id`).
- Đo bộ nhớ của Milvus sau khi nạp dữ liệu thật và của producer ở chế độ live.

## Dừng

```bash
docker compose down
```

Thêm `-v` để xoá mọi volume: dữ liệu Kafka, MinIO, etcd, Milvus và model đã tải trong `hf-cache`.
