import pytest

from common.schemas import make_chunk_id
from common.wikitext import split_chunks


def _text(n_words: int) -> str:
    return " ".join(f"w{index}" for index in range(n_words))


def test_chunks_have_exactly_100_words_and_short_last_chunk_is_kept():
    chunks = split_chunks(_text(250), 100)
    assert [len(chunk.split()) for chunk in chunks] == [100, 100, 50]


def test_chunks_are_disjoint_and_cover_the_text_in_order():
    text = _text(365)
    chunks = split_chunks(text, 100)
    assert " ".join(chunks).split() == text.split()            # không mất, không lặp, đúng thứ tự
    assert chunks[0].split()[-1] == "w99" and chunks[1].split()[0] == "w100"


@pytest.mark.parametrize("n_words, expected", [(0, 0), (1, 1), (99, 1), (100, 1), (101, 2), (200, 2), (201, 3)])
def test_chunk_count(n_words, expected):
    assert len(split_chunks(_text(n_words), 100)) == expected


def test_splits_on_any_whitespace_and_joins_with_single_space():
    chunks = split_chunks("a  b\nc\td e", 2)
    assert chunks == ["a b", "c d", "e"]


def test_empty_text_and_invalid_size():
    assert split_chunks("", 100) == []
    assert split_chunks(None, 100) == []
    with pytest.raises(ValueError):
        split_chunks("a b", 0)


def test_chunking_is_deterministic():
    text = _text(321)
    assert split_chunks(text, 100) == split_chunks(text, 100)


def test_chunk_id_is_deterministic_and_unique_per_chunk():
    ids = [make_chunk_id(1001, 5017, index) for index in range(3)]
    assert ids == ["1001:5017:0", "1001:5017:1", "1001:5017:2"]
    assert ids == [make_chunk_id(1001, 5017, index) for index in range(3)]
    assert make_chunk_id(1001, 5008, 0) != make_chunk_id(1001, 5017, 0)
