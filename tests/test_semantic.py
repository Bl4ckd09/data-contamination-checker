from data_contamination_checker.semantic import SemanticEmbedder


def test_semantic_similarity_prefers_related_sentences() -> None:
    embedder = SemanticEmbedder(dimension=2048)
    corpus = [
        "machine learning models require clean training data",
        "soccer players train daily for tournament performance",
    ]
    embedder.fit(corpus)

    query = embedder.transform("clean data improves machine learning model quality")
    related = embedder.transform("training data quality is important for machine learning")
    unrelated = embedder.transform("the football tournament starts next weekend")

    related_score = SemanticEmbedder.cosine_similarity(query, related)
    unrelated_score = SemanticEmbedder.cosine_similarity(query, unrelated)

    assert related_score > unrelated_score
    assert related_score > 0.3
