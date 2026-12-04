"""Chia CPU và RAM mà Docker đang có cho stack trong docker-compose.yml, rồi ghi kết quả vào file .env ở root của repo.

Chạy ở root của repo, mỗi khi đổi CPU hoặc RAM cấp cho Docker (Docker Desktop, .wslconfig):

    python src/scripts/autotune.py              # đọc `docker info`, ghi .env
    python src/scripts/autotune.py --dry-run    # chỉ in kết quả, không ghi
    python src/scripts/autotune.py --cpus 8 --mem-gib 7.7 --dry-run   # thử cho máy khác

docker compose tự đọc .env ở root của repo. Không có .env thì compose dùng giá trị mặc định ghi trong
docker-compose.yml. Script chỉ dùng thư viện chuẩn của Python và chỉ thay các khoá trong OWNED_KEYS; các khoá khác
trong .env được giữ nguyên.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

GIB = 1024 ** 3

# Hai job nhỏ (workers ghi Bronze, aggregator ghi Gold) mỗi job một core.
WORKERS_CORES = 1
AGGREGATOR_CORES = 1
# Ngoài hai job nhỏ, cứ 8 CPU thì chừa thêm 1 CPU cho Kafka, Milvus và ba driver trong app; Silver nhận phần còn lại.
# Đo bge-m3 trong container trên VM 8 CPU khi không có job nào khác: 2 luồng 1,24 chunk/s, 4 luồng 2,37, 5 luồng 2,65,
# 6 luồng 2,72, 7 luồng 2,28, 8 luồng 2,26. Từ 6 luồng trở lên không nhanh hơn nữa, còn các job khác thì mất CPU.
CPUS_PER_EXTRA_RESERVED = 8
# Core dư trên spark-worker cho job chạy tay khi ba job đang chạy (ví dụ `--export-shard`).
SPARE_CORES = 1
# Bộ nhớ JVM của mỗi executor (get_spark). spark-worker cấp tối đa SPARK_WORKER_MEMORY cho tổng các executor.
EXECUTOR_MEMORY_MB = 600

# Đỉnh bộ nhớ khi workers, Silver và aggregator cùng chạy (bge-m3, lô 8 chunk, 2-6 luồng embed); xem mục "Bộ nhớ" và
# "Chia CPU và RAM theo máy" trong doc/kafka_producer.md. Đơn vị GiB.
# PEAK_GIB theo `docker stats`, gồm cả page cache mà kernel thu hồi được; dùng để đặt mem_limit.
PEAK_GIB = {
    "app": 3.8,           # driver của cả ba job; docker stats có lần lên 4,6 GiB do page cache
    "spark-worker": 5.6,  # daemon, executor và tiến trình Python đã nạp bge-m3
    "milvus": 0.2,        # khi mới có vài chục vector; tăng theo số chunk đã nạp
    "kafka": 0.5,
    "minio": 0.3,
    "spark-master": 0.2,
    "etcd": 0.05,
    "producer": 0.02,
}
# Bộ nhớ ẩn danh (anon trong memory.stat của cgroup), phần kernel không thu hồi được; dùng để xét Docker có đủ RAM
# không. app đo được 3,6-3,8 GiB, spark-worker 5,2 GiB (Silver 1 core) và 4,2-4,3 GiB (5-6 core); container nhỏ lấy
# số của docker stats. Cộng đỉnh của từng container nên lớn hơn đỉnh đo cùng lúc (9,6 GiB).
ANON_PEAK_GIB = dict(PEAK_GIB, **{"app": 3.8, "spark-worker": 5.2})
# Tiến trình bge-m3 tốn thêm khoảng 12 MiB RSS cho mỗi luồng torch (đo: 2316 MiB ở 2 luồng, 2387 MiB ở 8 luồng).
WORKER_GIB_PER_EXTRA_THREAD = 0.02
BASE_THREADS = 2
# Số chunk mỗi lô embed. Ở 6 luồng, lô 16 và 32 chậm hơn lô 8 (2,32 và 2,34 so với 2,65 chunk/s) và tốn thêm
# 200-460 MiB RSS; lô 4 nhanh hơn khoảng 6% nhưng mới đo một lần.
ENCODER_BATCH = 8
# RAM cho kernel của VM Docker, dockerd, containerd; không container nào được dùng phần này. Trên máy này, phần VM
# dùng ngoài các container (MemTotal - MemAvailable - tổng docker stats) khoảng 1-1,4 GiB, một phần là page cache.
VM_RESERVE_GIB = 1.0
# Dư dưới mức này so với đỉnh ước tính thì báo "RAM vừa đủ".
TIGHT_MARGIN_GIB = 1.0
# mem_limit = đỉnh đo được x HEADROOM, làm tròn lên bội số của ROUND_MB.
HEADROOM = 1.3
ROUND_MB = 256
# Container nhỏ giữ giới hạn cố định; đỉnh đo được của chúng thấp hơn nhiều.
FIXED_LIMITS_MB = {
    "kafka": 768, "kafka-init": 384, "producer": 512, "minio": 512, "minio-init": 128, "etcd": 256, "spark-master": 384,
}
# Milvus tăng RAM theo số chunk (khoảng 8 KB mỗi chunk): ít nhất 1792m (khoảng 130 nghìn chunk), nhiều nhất 8 GiB.
MILVUS_MIN_MB = 1792
MILVUS_MAX_MB = 8192

SERVICES = ["kafka", "kafka-init", "producer", "minio", "minio-init", "etcd", "milvus", "spark-master", "spark-worker",
            "app"]


def mem_key(service: str) -> str:
    return service.upper().replace("-", "_") + "_MEM_LIMIT"


OWNED_KEYS = ["SPARK_WORKER_CORES", "SPARK_WORKER_MEMORY", "SILVER_CORES", "WORKERS_CORES", "AGGREGATOR_CORES",
              "EMBED_THREADS", "ENCODER_BATCH"] + [mem_key(service) for service in SERVICES]
BEGIN_MARK = "# >>> autotune: sinh bởi src/scripts/autotune.py, chạy lại script thay vì sửa tay"
END_MARK = "# <<< autotune"


@dataclass
class Plan:
    cpus: int
    mem_gib: float
    silver_cores: int
    workers_cores: int
    aggregator_cores: int
    worker_cores: int
    worker_memory_mb: int
    embed_threads: int
    encoder_batch: int
    mem_limits_mb: dict[str, int]
    peak_gib: float          # bộ nhớ không thu hồi được của cả stack lúc cao nhất, khi ba job cùng chạy
    need_gib: float          # peak_gib + VM_RESERVE_GIB
    fits: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def env(self) -> dict[str, str]:
        values = {
            "SPARK_WORKER_CORES": str(self.worker_cores),
            "SPARK_WORKER_MEMORY": f"{self.worker_memory_mb}m",
            "SILVER_CORES": str(self.silver_cores),
            "WORKERS_CORES": str(self.workers_cores),
            "AGGREGATOR_CORES": str(self.aggregator_cores),
            "EMBED_THREADS": str(self.embed_threads),
            "ENCODER_BATCH": str(self.encoder_batch),
        }
        values.update({mem_key(service): f"{mb}m" for service, mb in self.mem_limits_mb.items()})
        return values


def round_up(mb: float) -> int:
    return int(math.ceil(mb / ROUND_MB) * ROUND_MB)


def round_down(mb: float) -> int:
    return int(math.floor(mb / ROUND_MB) * ROUND_MB)


def worker_peak_gib(threads: int) -> float:
    """Đỉnh ước tính của spark-worker khi Silver embed bằng ``threads`` luồng."""
    return PEAK_GIB["spark-worker"] + WORKER_GIB_PER_EXTRA_THREAD * max(0, threads - BASE_THREADS)


def stack_peak_gib(threads: int) -> float:
    """Bộ nhớ không thu hồi được của cả stack lúc cao nhất, khi Silver embed bằng ``threads`` luồng."""
    return sum(ANON_PEAK_GIB.values()) + worker_peak_gib(threads) - PEAK_GIB["spark-worker"]


def plan(cpus: int, mem_bytes: int) -> Plan:
    """Tính cấu hình cho Docker có ``cpus`` CPU và ``mem_bytes`` byte RAM. Hàm thuần, không gọi Docker."""
    if cpus < 1 or mem_bytes <= 0:
        raise ValueError("cpus phải >= 1 và mem_bytes phải > 0.")
    mem_gib = mem_bytes / GIB
    reasons: list[str] = []
    warnings: list[str] = []

    # CPU
    small = WORKERS_CORES + AGGREGATOR_CORES
    services = cpus // CPUS_PER_EXTRA_RESERVED
    silver = max(1, cpus - small - services)
    threads = silver
    worker_cores = silver + small + SPARE_CORES
    reasons.append(f"Silver {silver} core = {cpus} CPU - {small} cho workers và aggregator - {services} cho Kafka, "
                   f"Milvus và các driver. Silver chạy thành một executor với spark.task.cpus={silver}: mỗi lúc một "
                   f"task, một bản bge-m3, embed bằng {threads} luồng.")
    reasons.append(f"spark-worker {worker_cores} core = Silver {silver} + workers {WORKERS_CORES} + aggregator "
                   f"{AGGREGATOR_CORES} + {SPARE_CORES} core dư cho job chạy tay (ví dụ --export-shard).")
    if cpus < small + 1:
        warnings.append(f"Docker chỉ có {cpus} CPU: ba job sẽ tranh CPU, Silver embed rất chậm.")

    reasons.append(f"ENCODER_BATCH={ENCODER_BATCH}: lô lớn hơn không embed nhanh hơn mà tốn thêm RAM.")

    # RAM
    avail = mem_gib - VM_RESERVE_GIB
    peaks = dict(PEAK_GIB, **{"spark-worker": worker_peak_gib(threads)})
    peak = stack_peak_gib(threads)
    need = peak + VM_RESERVE_GIB
    fits = mem_gib >= need
    limits = dict(FIXED_LIMITS_MB)
    # Không hạ giới hạn của app và spark-worker xuống gần đỉnh khi RAM chật: cgroup sát giới hạn thì kernel thu hồi bộ
    # nhớ liên tục (spark-worker từng lên 93% ở 6144m), còn app ở 2048m đã bị kill.
    for service in ("app", "spark-worker"):
        limits[service] = round_up(peaks[service] * HEADROOM * 1024)
    # Milvus nhận phần RAM còn lại khi các container khác đang ở đỉnh.
    milvus_room = round_down((avail - (peak - ANON_PEAK_GIB["milvus"])) * 1024)
    limits["milvus"] = max(MILVUS_MIN_MB, min(MILVUS_MAX_MB, milvus_room))
    reasons.append(f"app {limits['app']}m, spark-worker {limits['spark-worker']}m: đỉnh {peaks['app']:.1f} và "
                   f"{peaks['spark-worker']:.1f} GiB x {HEADROOM} (đỉnh spark-worker ước tính theo số luồng).")
    reasons.append(f"milvus {limits['milvus']}m: phần RAM còn lại khi các container khác ở đỉnh, giới hạn trong "
                   f"{MILVUS_MIN_MB}m-{MILVUS_MAX_MB}m. RAM của Milvus tăng theo số chunk đã nạp.")
    total_limits = sum(limits[service] for service in SERVICES if not service.endswith("-init")) / 1024
    if fits and avail - peak < TIGHT_MARGIN_GIB:
        reasons.append(f"RAM vừa đủ: lúc cao nhất stack giữ khoảng {peak:.1f} GiB không thu hồi được, Docker còn "
                       f"{avail:.1f} GiB sau phần của VM. Page cache sẽ bị thu hồi thường xuyên. Tổng mem_limit là "
                       f"{total_limits:.1f} GiB, nên nếu một container vượt đỉnh đã đo trong lúc các container khác "
                       "cũng ở đỉnh thì VM có thể hết RAM; đặt swap cho VM (ví dụ swap=8GB trong .wslconfig) để đỡ.")
    if not fits:
        warnings.append(
            f"Docker có {mem_gib:.1f} GiB RAM, nhưng ba job chạy cùng lúc cần khoảng {need:.1f} GiB ({peak:.1f} GiB "
            f"bộ nhớ không thu hồi được lúc cao nhất + {VM_RESERVE_GIB:.0f} GiB cho VM). Container có thể bị kill vì "
            "hết bộ nhớ.\n"
            "  Trên Windows (WSL 2), mở %UserProfile%\\.wslconfig và đặt:\n"
            "    [wsl2]\n"
            "    memory=12GB\n"
            "    swap=8GB\n"
            "  rồi chạy `wsl --shutdown`, mở lại Docker Desktop và chạy lại script này.\n"
            "  Trên macOS hoặc Docker Desktop không dùng WSL: tăng Memory trong Settings > Resources.")
    worker_memory = EXECUTOR_MEMORY_MB * (3 + SPARE_CORES) + 100
    return Plan(cpus=cpus, mem_gib=mem_gib, silver_cores=silver, workers_cores=WORKERS_CORES,
                aggregator_cores=AGGREGATOR_CORES, worker_cores=worker_cores, worker_memory_mb=worker_memory,
                embed_threads=threads, encoder_batch=ENCODER_BATCH, mem_limits_mb={s: limits[s] for s in SERVICES},
                peak_gib=peak, need_gib=need, fits=fits, reasons=reasons, warnings=warnings)


def merge_env(existing: str, values: dict[str, str]) -> str:
    """Thay khối autotune trong nội dung .env bằng ``values``; giữ mọi dòng khác (khoá không thuộc OWNED_KEYS,
    comment)."""
    kept: list[str] = []
    inside = False
    for line in existing.splitlines():
        stripped = line.strip()
        if stripped == BEGIN_MARK:
            inside = True
            continue
        if stripped == END_MARK:
            inside = False
            continue
        key = stripped.split("=", 1)[0].strip() if "=" in stripped and not stripped.startswith("#") else None
        if inside or key in values:
            continue
        kept.append(line)
    while kept and not kept[-1].strip():
        kept.pop()
    block = [BEGIN_MARK, *(f"{key}={value}" for key, value in values.items()), END_MARK]
    return "\n".join(kept + ([""] if kept else []) + block) + "\n"


def docker_resources() -> tuple[int, int]:
    """Số CPU và RAM (byte) của VM/host mà Docker đang chạy, theo `docker info`."""
    try:
        output = subprocess.run(["docker", "info", "--format", "{{json .}}"], capture_output=True, text=True,
                                check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Không đọc được `docker info` ({error}). Docker đã chạy chưa? Có thể truyền --cpus và "
                         "--mem-gib để tính tay.") from error
    info = json.loads(output)
    return int(info["NCPU"]), int(info["MemTotal"])


def report(result: Plan) -> str:
    lines = [f"Docker: {result.cpus} CPU, {result.mem_gib:.1f} GiB RAM. Khi ba job cùng chạy, stack giữ khoảng "
             f"{result.peak_gib:.1f} GiB không thu hồi được lúc cao nhất (cần {result.need_gib:.1f} GiB tính cả VM).",
             "", "Lý do:"]
    lines += [f"- {reason}" for reason in result.reasons]
    lines += ["", "Giá trị:"] + [f"  {key}={value}" for key, value in result.env().items()]
    if result.warnings:
        lines += [""] + [f"CẢNH BÁO: {warning}" for warning in result.warnings]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chia CPU và RAM của Docker cho stack, ghi vào .env.")
    parser.add_argument("--cpus", type=int, help="Bỏ qua `docker info`, dùng số CPU này.")
    parser.add_argument("--mem-gib", type=float, help="Bỏ qua `docker info`, dùng số GiB RAM này.")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[2] / ".env")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in kết quả, không ghi .env.")
    args = parser.parse_args(argv)
    # Khi stdout là pipe hoặc file trên Windows, Python mặc định dùng code page của hệ thống (cp1252, cp932...),
    # không in được tiếng Việt.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.cpus and args.mem_gib:
        cpus, mem_bytes = args.cpus, int(args.mem_gib * GIB)
    else:
        cpus, mem_bytes = docker_resources()
        cpus = args.cpus or cpus
        mem_bytes = int(args.mem_gib * GIB) if args.mem_gib else mem_bytes
    result = plan(cpus, mem_bytes)
    print(report(result))
    if not args.dry_run:
        existing = args.env_file.read_text(encoding="utf-8") if args.env_file.exists() else ""
        args.env_file.write_text(merge_env(existing, result.env()), encoding="utf-8", newline="\n")
        print(f"\nĐã ghi {args.env_file}. Chạy `docker compose up -d` để áp dụng (compose tạo lại container có "
              "cấu hình đổi).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
