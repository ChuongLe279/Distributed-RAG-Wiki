from dataclasses import dataclass

@dataclass
class metrics:
    """
    Cần đo các độ đo sau đây:
        1. Processing Throughput: Số bài viết được xử lý trong một đơn vị thời gian (Articles/s).
        2. Update Latency: Thời gian từ khi bài viết được tạo mới hoặc chỉnh sửa trên Wikipedia đến khi dữ liệu tương ứng được cập nhật vào chỉ mục (s).
        3. Data Freshness: Độ trễ giữa phiên bản dữ liệu hiện tại trong hệ thống và phiên bản mới nhất trên Wikipedia (s).
        4. Speedup: Tỷ lệ tăng tốc độ xử lý khi sử dụng nhiều node so với một node (lần).
        5. Parallel Efficiency: Mức độ hiệu quả trong việc sử dụng tài nguyên tính toán của các node trong hệ thống phân tán (%).
        6. Retrieval Latency: Thời gian từ khi nhận câu truy vấn đến khi trả về các đoạn văn bản liên quan (ms).
        7. Recall/Precision/Accuracy: Chất lượng câu trả lời.
        8. End-to-End Latency: Tổng thời gian từ khi hệ thống nhận câu hỏi của người dùng đến khi hoàn thành việc sinh câu trả lời (s).
        9. Update Success Rate: Tỷ lệ bài viết được cập nhật thành công.
        10. Load Balance: Mức độ cân bằng khối lượng công việc giữa các node.
    """
    def processing_throughput(self):
        raise NotImplementedError
    
    def update_latency(self):
        raise NotImplementedError

    def data_freshness(self):
        raise NotImplementedError

    def speedup(self):
        raise NotImplementedError

    def parallel_efficiency(self):
        raise NotImplementedError

    def retrieval_latency(self):
        raise NotImplementedError

    def recall(self):
        raise NotImplementedError

    def precision(self):
        raise NotImplementedError

    def accuracy(self):
        raise NotImplementedError

    def end_to_end_latency(self):
        raise NotImplementedError

    def update_success_rate(self):
        raise NotImplementedError

    def load_balance(self):
        raise NotImplementedError

    def print_all_metric(self):
        raise NotImplementedError