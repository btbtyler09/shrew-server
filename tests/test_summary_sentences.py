"""The summary of a document is made of whole sentences of its pages. A value or a short form is never cut."""
import itertools
import re

import pytest

from app import doc_summary as ds

BUDGET = 4000


def summary(*pages, max_chars=BUDGET):
    """The deterministic summary of these page summaries. Each page is an abstract, so each is used."""
    doc = {"doc_id": "d", "pages": [{"page": i, "ok": True, "page_summary": text} for i, text in enumerate(pages, start=1)],
           "chunks": [{"page": i, "pages": [i], "section_type": "abstract"} for i in range(1, len(pages) + 1)]}
    return ds.compose_document_summary(doc, max_chars=max_chars)


def plain(text):
    return " ".join(text.split())


ONE = [
    "The survey finds a need of $472.6 billion for the next 20 years.",
    "The rate of recycling rose in the year to 53.9%.",
    "The measured pressure of the pump was 3.5. The test then ended.",
    "The report comes from the U.S. Department of Energy.",
    "The limits stand in section 4.2.1 of the standard. See www.example.org for more.",
    "The file plan.v2.pdf has 1.250,75 EUR and 1,250.75 USD in it.",
    "The work was done by Example Inc. Boston and Sample Corp. Denver for Dr. A. B. Person.",
    "Pump No. P-101 stands in Fig. 4, and St. Mary's Bridge in Vol. II of the report.",
    "The part is approx. 5 mm wide, i.e. thinner than the old one, e.g. in cooling water at 7.5 bar.",
    "The plan has three parts: 1. Scope 2. Terms 3. Costs.",
    "Is the valve open? Yes! It opens at 6.0 bar.",
    'The sign says "Do not enter." The door is locked.',
    "The meeting starts at 9 a.m. Monday. The parts cost .75 each, or 1.5e-3 of the total.",
    "The address is 10.0.0.1:8080, and the mail goes to a.person@example.org.",
    "Der Bericht nennt Nr. A5 und ca. 3,5 Mio. Euro. La Sra. Ejemplo firma.",
    "The first line\nand the second line. A third line.",
]


@pytest.mark.parametrize("text", ONE)
def test_a_summary_of_one_page_is_as_the_page_has_it(text):
    assert plain(summary(text)[0]) == plain(text)


@pytest.mark.parametrize("text, sentences", [
    ("The pump runs. The valve is shut.", ["The pump runs.", "The valve is shut."]),
    ("It rose to 53.9%. The test ended in 2020. Then it fell.", ["It rose to 53.9%.", "The test ended in 2020.", "Then it fell."]),
    ('It says "Stop." The door is shut.', ['It says "Stop."', "The door is shut."]),
    ("Does it run? Yes! It does.", ["Does it run?", "Yes!", "It does."]),
    ("The end.\n- The next point.", ["The end.", "- The next point."]),
    ("Насос работает. Клапан закрыт.", ["Насос работает.", "Клапан закрыт."]),
    ("公差は0.5です。次の章。第三章！", ["公差は0.5です。", "次の章。", "第三章！"]),
    ("The part, approx. five of them, is old.", ["The part, approx. five of them, is old."]),
    ("The U.S. Army and J. Person agree.", ["The U.S. Army and J. Person agree."]),
    ("The plant stands in Sample County, TX. It is new.", ["The plant stands in Sample County, TX.", "It is new."]),
    ("The flow is up to 400 GPM. The PDF. The end.", ["The flow is up to 400 GPM.", "The PDF.", "The end."]),
    ("See SAMPLE LTD. BOSTON and DWG. A on SHT. B.", ["See SAMPLE LTD. BOSTON and DWG. A on SHT. B."]),
    ("2. Terms of the contract. The next one.", ["2. Terms of the contract.", "The next one."]),
])
def test_where_a_sentence_ends(text, sentences):
    assert ds._sentences(text) == sentences


@pytest.mark.parametrize("piece", [
    "18 in. Pipe", "40 lbs. Packaging", "6 sq. ft. Panels", "2 yd. Cable", "5 gal. Solvent", "25 oz. Liquid", "12 kg. Freight", "4 cc. Epoxy",
    "14.30 hrs. Shift", "3 cu. ft. Packing", "Pg. Annex", "Pgs. B and C", "Par. II", "Seq. Table C", "Exh. Schedule D", "Att. E", "Apdx. Table F",
    "Secs. J and K", "Chs. I and II", "Iss. H", "Ann. G", "op. cit. Table C", "Ibid. Table C", "et al. The", "12 Sample Av. North", "8 Sample Bd. North",
    "14 Sample Ct. Building", "9 Sample Rte. Depot", "44 Sample Avda. Norte", "Hr. Muster", "Fr. Muster", "Okt. Bericht", "Dez. Bericht",
    "Mär. Bericht", "3 Mrd. Euro", "5 Tsd. Euro", "S. 42 ff. Anhang B", "usw. Anhang B", "Cía. Ejemplo", "cap. II", "pág. IV", "págs. IV",
    "núm. II", "ej. II", "arts. IV", "aprox. IV", "Mme. Exemple", "Mlle. Exemple", "réf. Annexe B", "éd. Exemple", "trad. Exemple", "févr. Rapport",
])
def test_a_short_form_or_a_unit_ends_no_sentence(piece):
    assert ds._sentences(f"The list names {piece} for the work. The next one follows.") == [
        f"The list names {piece} for the work.", "The next one follows."]


VALUE = re.compile(r"[$€£]?\w*\d[\w.,:/%°@-]*|(?:[A-Za-z]\.){2,}|\w+(?:[.@]\w+)+")


def values(text):
    return {v.rstrip(".,:") for v in VALUE.findall(text)}


@pytest.mark.parametrize("max_chars", [200, 330, BUDGET])
def test_each_value_of_the_summary_stands_in_the_pages(max_chars):
    """In any order of the pages, also when sentences are left out as repeated or for the space."""
    texts = [t for t in ONE if "\n" not in t]
    for pages in itertools.chain(itertools.permutations(texts[:9], 2), zip(texts, texts[3:], texts[7:]), [texts, texts[::-1], texts + texts[:5]]):
        found, _ = summary(*pages, max_chars=max_chars)
        there = set().union(*map(values, pages))
        assert found and len(found) <= max_chars
        assert values(found) <= there, (pages, values(found) - there)
        rest = found                    # whole sentences of the pages in their order, and nothing between them
        for sentence in (one for page in pages for one in ds._sentences(page)):
            if rest == sentence or rest.startswith(sentence + " "):
                rest = rest[len(sentence) + 1:]
        assert rest == "", (pages, rest)


def test_a_repeated_sentence_is_left_out_as_a_whole():
    first = "The survey of the water works finds a need of $472.6 billion."
    found, report = summary(first, first + " The pumps cost 53.9% of it.")
    assert found == first + " The pumps cost 53.9% of it." and report["sentences_dropped_as_duplicate"] == 1


# --- the first sentence is longer than the space

LONG = "The survey of the U.S. Department of Energy covers " + "many old pumps and " * 9 + "finds a need of $472.6 billion for them."


@pytest.mark.parametrize("cut", [lambda text, n: summary(text, max_chars=n)[0], ds._cut_to_budget])
def test_a_first_sentence_over_the_space_is_cut_between_words(cut):
    for space in range(30, len(LONG)):
        found = cut(LONG, space)
        assert found and len(found) <= space and found.endswith("...")
        kept = found.removesuffix("...")
        assert LONG.startswith(kept) and LONG[len(kept)] == " "
        assert "472" not in kept or "$472.6 billion" in kept       # never a part of an amount


def test_one_long_word_gives_no_summary():
    assert ds._cut_to_budget("x" * 5000, 4000) is None
    assert summary("x" * 5000)[0] is None


def test_an_answer_over_the_space_ends_with_a_whole_sentence():
    text = "The rate rose to 53.9%. " * 3 + "The U.S. Army paid $472.6 billion."
    assert ds._cut_to_budget(text, 80) == plain("The rate rose to 53.9%. " * 3)
    assert ds._cut_to_budget(text, 4000) == text
