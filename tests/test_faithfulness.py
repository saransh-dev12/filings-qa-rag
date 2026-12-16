from filings_qa.generation.answer import ABSTAIN_TEXT
from filings_qa.generation.faithfulness import check_faithfulness

SOURCES = {
    1: "Total net sales | 478,834 | 416,161 | 391,035",
    2: "Microsoft Cloud revenue increased 27% to $214.4 billion.",
}


def test_supported_claim_with_matching_number_passes():
    rep = check_faithfulness("Total net sales were 478,834 million [1].", SOURCES)
    assert rep.n_claims == 1 and rep.n_supported == 1 and rep.score == 1.0


def test_number_not_in_cited_source_fails():
    rep = check_faithfulness("Total net sales were 999,999 million [1].", SOURCES)
    assert rep.n_supported == 0 and rep.unsupported


def test_claim_without_citation_is_unsupported():
    rep = check_faithfulness("Microsoft Cloud revenue increased 27%.", SOURCES)
    assert rep.n_claims == 1 and rep.n_supported == 0


def test_invalid_citation_index_is_reported():
    rep = check_faithfulness("Cloud revenue increased 27% to $214.4 billion [7].", SOURCES)
    assert rep.invalid_citations == [7]
    assert rep.n_supported == 0


def test_abstention_is_not_counted_as_a_claim():
    rep = check_faithfulness(ABSTAIN_TEXT, SOURCES)
    assert rep.n_claims == 0 and rep.n_abstain == 1 and rep.score is None


def test_coverage_threshold_counts_content_words():
    rep = check_faithfulness("Banana republic zebra quartz increased 27% [2].", SOURCES)
    assert rep.n_supported == 0  # most content words are absent from the source
