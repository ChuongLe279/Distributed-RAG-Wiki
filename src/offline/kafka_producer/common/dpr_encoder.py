"""Bộ mã hoá passage của DPR, dùng cho nhánh streaming.

- Model: facebook/dpr-ctx_encoder-single-nq-base.
- Đầu vào: tiêu đề và passage, được tokenizer ghép thành ``[CLS] title [SEP] passage [SEP]``.
- Đầu ra: ``pooler_output``, tức vector 768 chiều của token [CLS].
- Vector KHÔNG được chuẩn hoá độ dài, vì DPR so khớp bằng tích vô hướng (inner product).
"""
from collections.abc import Sequence

import numpy as np

from common import config
from common.schemas import EMBEDDING_DIM

CTX_ENCODER_NAME = "facebook/dpr-ctx_encoder-single-nq-base"

_ENCODER = None


class DprPassageEncoder:
    def __init__(self, model_name: str = CTX_ENCODER_NAME, num_threads: int | None = 2) -> None:
        import torch
        from transformers import DPRContextEncoder, DPRContextEncoderTokenizerFast

        if num_threads:
            torch.set_num_threads(num_threads)
        self._torch = torch
        self.tokenizer = DPRContextEncoderTokenizerFast.from_pretrained(model_name)
        self.model = DPRContextEncoder.from_pretrained(model_name)
        self.model.eval()

    def encode(
        self, titles: Sequence[str], passages: Sequence[str],
        max_length: int | None = None, batch_size: int | None = None,
    ) -> np.ndarray:
        """Mã hoá từng cặp (tiêu đề, passage). Trả về ma trận float32, mỗi hàng là một vector 768 chiều."""
        if len(titles) != len(passages):
            raise ValueError("titles và passages phải cùng độ dài.")
        max_length = max_length or config.ENCODER_MAX_LEN
        batch_size = batch_size or config.ENCODER_BATCH
        # Xếp các cặp theo độ dài để mỗi lô gồm các cặp dài gần bằng nhau, bớt token padding phải tính.
        # Kết quả vẫn trả về đúng thứ tự đầu vào.
        order = sorted(range(len(passages)), key=lambda index: len(titles[index]) + len(passages[index]))
        vectors = np.zeros((len(passages), EMBEDDING_DIM), dtype=np.float32)
        with self._torch.inference_mode():
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                inputs = self.tokenizer(
                    [titles[index] for index in batch], [passages[index] for index in batch],
                    truncation=True, max_length=max_length, padding=True, return_tensors="pt",
                )
                vectors[batch] = self.model(**inputs).pooler_output.cpu().numpy()
        return vectors


def get_encoder() -> DprPassageEncoder:
    """Trả về encoder dùng chung của tiến trình; model chỉ được nạp ở lần gọi đầu tiên.

    Spark tái sử dụng tiến trình Python giữa các lô dữ liệu, nên model không bị nạp lại nhiều lần.
    """
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = DprPassageEncoder()
    return _ENCODER
