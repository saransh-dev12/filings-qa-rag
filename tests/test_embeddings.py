import numpy as np

from filings_qa.embeddings import HashingEmbedder


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder(dim=128)
    a = emb.embed_query("total net sales fiscal 2026")
    b = emb.embed_query("total net sales fiscal 2026")
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0)


def test_similar_texts_are_closer_than_unrelated_ones():
    emb = HashingEmbedder(dim=512)
    q = emb.embed_query("cloud revenue growth")
    near = emb.embed_query("Microsoft Cloud revenue growth increased")
    far = emb.embed_query("visa dividend and treasury stock repurchases")
    assert float(q @ near) > float(q @ far)


def test_empty_text_gives_zero_vector_not_nan():
    vec = HashingEmbedder(dim=16).embed_query("the and of")
    assert np.all(np.isfinite(vec)) and np.allclose(vec, 0)
