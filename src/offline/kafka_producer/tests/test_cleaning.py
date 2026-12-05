import json
from pathlib import Path

import pytest

from common.wikitext import (
    KIND_DISAMBIGUATION, KIND_EMPTY, KIND_OK, KIND_REDIRECT,
    classify_and_clean, clean_wikitext, is_disambiguation, is_redirect,
)

FIXTURE = Path(__file__).parent / "fixtures" / "replay_sample.jsonl"


def _fixture(revision_id: int) -> dict:
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        message = json.loads(line)
        if message["revision_id"] == revision_id:
            return message
    raise KeyError(revision_id)


# làm sạch

def test_prose_is_kept_and_markup_removed():
    text = "'''Tarn Hollow''' is a small [[glacial lake|lake]] in the ''Wetherby'' uplands.\n\nIt is fed by [[stream]]s."
    assert clean_wikitext(text) == "Tarn Hollow is a small lake in the Wetherby uplands.\nIt is fed by streams."


def test_tables_are_removed():
    text = 'Before the table.\n{| class="wikitable"\n|-\n! Year !! Boats\n|-\n| 1900 || 212\n|}\nAfter the table.'
    clean = clean_wikitext(text)
    assert clean == "Before the table.\nAfter the table."
    assert "1900" not in clean and "wikitable" not in clean


def test_infobox_and_other_templates_are_removed():
    text = "{{Infobox settlement\n| name = Quillon\n| population = 4,812\n}}\nQuillon is a town.{{citation needed|date=May 2020}} It has a harbour."
    clean = clean_wikitext(text)
    assert clean == "Quillon is a town. It has a harbour."


def test_nested_templates_are_removed():
    assert clean_wikitext("Start {{outer|{{inner|x}}|y}} end.") == "Start end."


@pytest.mark.parametrize("marker", ["*", "#", ";", ":", "**", "*#"])
def test_list_lines_are_removed(marker):
    text = f"A paragraph of prose.\n{marker} a list item\nAnother paragraph."
    assert clean_wikitext(text) == "A paragraph of prose.\nAnother paragraph."


def test_refs_files_categories_headings_comments_are_removed():
    text = (
        "== History ==\n"
        "The town grew quickly.<ref>Gazetteer, p. 4.</ref> It had a port.<ref name=\"a\" />\n"
        "[[File:Harbour.jpg|thumb|The inner basin]]\n"
        "<!-- hidden note -->\n"
        "[[Category:Fishing towns]]\n"
        "__NOTOC__\n"
        "=== Later years ===\n"
        "Trade declined."
    )
    clean = clean_wikitext(text)
    assert clean == "The town grew quickly. It had a port.\nTrade declined."
    for banned in ["History", "Gazetteer", "inner basin", "hidden", "Category", "Later years", "NOTOC"]:
        assert banned not in clean


def test_whitespace_is_normalised():
    clean = clean_wikitext("One   two three.\n\n\n   Four\tfive.  ")
    assert clean == "One two three.\nFour five."
    assert all(word for line in clean.split("\n") for word in line.split(" "))


def test_rich_fixture_article_keeps_only_prose():
    clean = clean_wikitext(_fixture(5009)["raw_wikitext"])
    for kept in ["Quillon Harbour is a fishing town", "Fishing remains the largest employer", "The harbour wall was rebuilt"]:
        assert kept in clean
    for banned in ["Infobox", "4,812", "wikitable", "Boats registered", "9,400", "Customs House", "numbered list",
                   "Definition of the term", "Gazetteer", "District Economic Survey", "thumb", "inner basin",
                   "Category", "Economy", "Landmarks", "{", "}", "[", "]", "|", "<", "="]:
        assert banned not in clean, banned


def test_empty_input():
    assert clean_wikitext("") == ""
    assert clean_wikitext(None) == ""


# redirect và định hướng

@pytest.mark.parametrize("text", [
    "#REDIRECT [[Target]]", "#redirect [[Target]]", "  \n#Redirect[[Target]] {{R from move}}", "# REDIRECT [[Target]]",
])
def test_redirect_detected(text):
    assert is_redirect(text)


@pytest.mark.parametrize("text", ["The #REDIRECT keyword in prose.", "'''Topic''' is a thing.", ""])
def test_non_redirect(text):
    assert not is_redirect(text)


@pytest.mark.parametrize("template", [
    "{{disambiguation}}", "{{Disambiguation}}", "{{disambig}}", "{{dab}}", "{{Dab}}", "{{disambiguation|geo}}",
    "{{Human name disambiguation}}", "{{place name disambiguation}}", "{{Road-disambiguation}}",
    "{{human_name_disambiguation}}",
])
def test_disambiguation_detected_by_template(template):
    assert is_disambiguation("Mercury", f"'''Mercury''' may refer to:\n* [[Mercury (planet)]]\n{template}")


def test_disambiguation_detected_by_title():
    assert is_disambiguation("Mercury (disambiguation)", "'''Mercury''' may refer to several things.")
    assert is_disambiguation("Mercury (Disambiguation) ", "text")


@pytest.mark.parametrize("text", [
    "{{about|the planet|other uses|Mercury (disambiguation)}}\n'''Mercury''' is a planet.",
    "'''Mercury''' is a planet.{{disambiguation needed|date=May 2020}}",
    "See also [[Mercury (disambiguation)]].",
    "{{Infobox planet|name=Mercury}} Mercury is a planet.",
])
def test_ordinary_article_is_not_disambiguation(text):
    assert not is_disambiguation("Mercury (planet)", text)


def test_classify_fixture_pages():
    assert classify_and_clean("Aldermoor Light", _fixture(5016)["raw_wikitext"]) == (KIND_REDIRECT, "")
    disambiguation = _fixture(5010)
    assert classify_and_clean(disambiguation["title"], disambiguation["raw_wikitext"]) == (KIND_DISAMBIGUATION, "")
    kind, clean = classify_and_clean("Tarn Hollow", _fixture(5017)["raw_wikitext"])
    assert kind == KIND_OK and clean.startswith("Tarn Hollow is a protected glacial lake")


def test_classify_page_with_no_prose_is_empty():
    assert classify_and_clean("List of things", "* one\n* two\n{{reflist}}\n[[Category:Lists]]") == (KIND_EMPTY, "")
