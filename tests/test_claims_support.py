import pytest

from rag_audit.claims import extract
from rag_audit.support import check
from rag_audit.text import numbers

HANDBOOK = ("The Tallis X2 battery lasts 14 hours on a full charge. Charging takes 90 minutes. "
            "The warranty covers the Tallis X2 for 24 months. It does not cover water damage.")


def test_citation_styles():
    cl = extract("The battery lasts long [1]. Charging is quick [2, 3]. "
                 "The warranty is generous [1-3]. Water damage is excluded "
                 "[c:0123456789abcdef].")
    assert [c.refs for c in cl] == [["1"], ["2", "3"], ["1", "2", "3"], ["0123456789abcdef"]]
    assert cl[0].text == "The battery lasts long."


def test_citation_after_the_full_stop_belongs_to_the_sentence():
    cl = extract("The battery lasts fourteen hours. [2] Charging takes ninety minutes.")
    assert cl[0].refs == ["2"] and cl[1].refs == []


def test_short_sentences_are_claims_only_if_cited():
    assert extract("See below. Thanks!") == []
    assert extract("Yes [4].")[0].refs == ["4"]


def test_huge_ranges_are_not_expanded():
    assert extract("The battery lasts long [1-100000].")[0].refs == ["1-100000"]


@pytest.mark.parametrize("claim, verdict", [
    ("The Tallis X2 battery lasts 14 hours.", "supported"),
    ("Charging the battery takes 90 minutes.", "supported"),
    ("The Tallis X2 battery lasts 40 hours.", "contradicted"),        # wrong number
    ("The warranty covers water damage.", "contradicted"),            # negation flipped
    ("The warranty covers the Tallis X2 for 24 months.", "supported"),  # not hurt by
                                                                        # next sentence
    ("The Zephyr Q9 battery lasts 14 hours.", "partial"),              # wrong name
    ("Solar panels reduce electricity bills.", "unsupported"),
])
def test_support(claim, verdict):
    assert check(claim, HANDBOOK).verdict == verdict


def test_scattered_words_do_not_add_up():
    passage = ("The battery is large. " + "Filler text about nothing. " * 5 +
               "It lasts a while. " + "More filler. " * 5 + "Hours are counted.")
    assert check("The battery lasts hours.", passage).verdict != "supported"


def test_number_forms():
    assert numbers("1,200 and 1200.0 and 3.5% and 2 million") == {"1200", "3.5%", "2000000"}
    assert "12" not in numbers("12%")
