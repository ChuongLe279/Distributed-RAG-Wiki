"""Làm sạch wikitext theo cách bài báo DPR tiền xử lý Wikipedia (dựa trên DrQA).

Các hàm ở đây là Python thuần, không phụ thuộc Spark.
"""
import re

import mwparserfromhell

KIND_OK = "ok"
KIND_REDIRECT = "redirect"
KIND_DISAMBIGUATION = "disambiguation"
KIND_EMPTY = "empty"

_REDIRECT = re.compile(r"^\s*#\s*redirect\b", re.IGNORECASE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_LIST_LINE = re.compile(r"^[ \t]*[*#;:]")
_MAGIC_WORD = re.compile(r"__[A-Z]+__")
_TABLE_LEFTOVER = re.compile(r"^\s*(\{\||\|\}|\|-|\||!)")
_DISAMBIGUATION_NAMES = {"disambiguation", "disambig", "dab"}
# Các thẻ bị xoá cùng toàn bộ nội dung bên trong. Thẻ định dạng (b, i, sub, small...) thì chỉ bỏ thẻ, giữ lại chữ.
_DROP_TAGS = {
    "ref", "references", "table", "gallery", "math", "chem", "timeline", "imagemap",
    "syntaxhighlight", "source", "score", "templatestyles", "noinclude", "div",
}
_DROP_LINK_PREFIXES = ("file:", "image:", "media:", "category:")


def is_redirect(wikitext: str) -> bool:
    """Kiểm tra trang redirect: trang chỉ để chuyển hướng sang bài khác, bắt đầu bằng #REDIRECT."""
    return bool(_REDIRECT.match(wikitext or ""))


def is_disambiguation(title: str, wikitext: str) -> bool:
    """Kiểm tra trang định hướng: trang liệt kê các bài trùng tên.

    Nhận diện qua template {{disambiguation}} và các biến thể, hoặc tiêu đề kết thúc bằng "(disambiguation)".
    """
    if (title or "").strip().lower().endswith("(disambiguation)"):
        return True
    # Tên template định hướng nào cũng chứa "disambig" hoặc "dab"; không có hai chuỗi này thì khỏi phân tích cả bài.
    lowered = (wikitext or "").lower()
    if "disambig" not in lowered and "dab" not in lowered:
        return False
    for template in mwparserfromhell.parse(wikitext or "").ifilter_templates(recursive=True):
        name = str(template.name).strip().lower().replace("_", " ")
        if name in _DISAMBIGUATION_NAMES or name.endswith((" disambiguation", "-disambiguation")):
            return True
    return False


def _remove(code, node) -> None:
    try:
        code.remove(node)
    except ValueError:
        pass  # phần tử này nằm bên trong một phần tử đã bị xoá trước đó


def clean_wikitext(wikitext: str) -> str:
    """Làm sạch wikitext: chỉ giữ các đoạn văn xuôi; bỏ bảng, infobox, template, danh sách, chú thích, ảnh,
    category và tiêu đề mục.

    Kết quả: các đoạn văn nối bằng "\\n", các từ trong đoạn cách nhau đúng một dấu cách.
    """
    text = _COMMENT.sub("", wikitext or "")
    # Phải bỏ các dòng danh sách trước khi phân tích cú pháp: sau khi gỡ ký hiệu wiki thì không còn nhận ra
    # dòng nào là danh sách.
    text = "\n".join(line for line in text.split("\n") if not _LIST_LINE.match(line))
    code = mwparserfromhell.parse(text)
    for node in code.filter_templates(recursive=True):
        _remove(code, node)
    for node in code.filter_tags(recursive=True):
        if str(node.tag).strip().lower() in _DROP_TAGS:
            _remove(code, node)
    for node in code.filter_wikilinks(recursive=True):
        if str(node.title).strip().lower().startswith(_DROP_LINK_PREFIXES):
            _remove(code, node)
    for node in code.filter_headings(recursive=True):
        _remove(code, node)
    stripped = _MAGIC_WORD.sub("", code.strip_code(normalize=True, collapse=True))
    paragraphs = []
    for line in stripped.split("\n"):
        if _TABLE_LEFTOVER.match(line):  # dòng còn sót của bảng viết sai cú pháp, parser không nhận ra là bảng
            continue
        words = line.split()
        if words:
            paragraphs.append(" ".join(words))
    return "\n".join(paragraphs)


def classify_and_clean(title: str, wikitext: str) -> tuple[str, str]:
    """Phân loại trang rồi làm sạch. Trả về (loại trang, văn bản sạch); chỉ trang loại "ok" mới có văn bản."""
    if is_redirect(wikitext):
        return KIND_REDIRECT, ""
    if is_disambiguation(title, wikitext):
        return KIND_DISAMBIGUATION, ""
    clean = clean_wikitext(wikitext)
    if not clean:
        return KIND_EMPTY, ""
    return KIND_OK, clean


def split_chunks(clean_text: str, chunk_words: int = 100) -> list[str]:
    """Cắt văn bản thành các đoạn nối tiếp nhau, không chồng lấn, mỗi đoạn ``chunk_words`` từ.

    Đoạn cuối có thể ngắn hơn.
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words phải lớn hơn 0.")
    words = (clean_text or "").split()
    return [" ".join(words[start:start + chunk_words]) for start in range(0, len(words), chunk_words)]
