from filings_qa.parse import html_to_text, split_sections


def test_html_to_text_flattens_tables_and_drops_hidden_xbrl(sample_html):
    text = html_to_text(sample_html)
    assert "hidden facts" not in text
    assert "Total net sales | 478,834 | 416,161" in text
    assert "Net income | 132,175 | 112,010" in text
    assert "Management’s Discussion and Analysis" in text or "Management's" in text


def test_split_sections_labels_parts_and_items(sample_html):
    sections = split_sections(html_to_text(sample_html))
    labels = [s.label for s in sections]
    assert labels[0] == "Preamble"
    assert "Part I Item 1" in labels
    assert "Part I Item 1A" in labels
    assert "Part II Item 7" in labels
    assert "Part II Item 8" in labels


def test_cross_reference_is_not_treated_as_a_heading(sample_html):
    sections = split_sections(html_to_text(sample_html))
    risk = next(s for s in sections if s.label == "Part I Item 1A")
    assert "refers to Item 7 of this report" in risk.text
    assert all(s.label != "Part I Item 7" for s in sections)


def test_table_heading_row_is_recognised():
    text = (
        "Item 1. | Financial Statements (Unaudited) | 3\n"
        "Body of the first item.\n"
        "Item 2. | Management's Discussion | 29\n"
        "Body of item two."
    )
    labels = [s.label for s in split_sections(text)]
    assert "Item 1" in " ".join(labels) and "Item 2" in " ".join(labels)
