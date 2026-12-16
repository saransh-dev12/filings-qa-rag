from filings_qa.text import (
    content_terms,
    extract_numbers,
    normalize_for_match,
    split_sentences,
    tokenize,
)


def test_normalize_for_match_folds_case_quotes_and_whitespace():
    assert normalize_for_match("Management’s  Discussion\n\tand   Analysis") == (
        "management's discussion and analysis"
    )


def test_tokenize_drops_stopwords_and_keeps_numbers():
    assert tokenize("What were the net sales of 478,834 in 2026?") == [
        "net",
        "sales",
        "478",
        "834",
        "2026",
    ]


def test_content_terms_is_a_set_of_tokens():
    assert content_terms("sales sales of the year") == {"sales", "year"}


def test_extract_numbers_normalises_commas_and_currency():
    assert extract_numbers("Revenue was $383,285 million, up 26.3% (see 2025).") == {
        "383285",
        "26.3",
        "2025",
    }


def test_split_sentences_keeps_table_rows_whole():
    text = "Total net sales | 478,834 | 416,161\nThe fiscal year ends in September. It is 52 weeks."
    parts = split_sentences(text)
    assert parts[0] == "Total net sales | 478,834 | 416,161"
    assert parts[1] == "The fiscal year ends in September."
    assert parts[2] == "It is 52 weeks."
