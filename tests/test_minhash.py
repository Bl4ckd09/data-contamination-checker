from data_contamination_checker.minhash import MinHasher
from data_contamination_checker.text_utils import char_ngrams


def test_identical_texts_have_full_minhash_similarity() -> None:
    minhasher = MinHasher(num_hashes=64)
    text = "the quick brown fox jumps over the lazy dog"
    sig_a = minhasher.signature(char_ngrams(text, ngram_size=4))
    sig_b = minhasher.signature(char_ngrams(text, ngram_size=4))

    assert MinHasher.similarity(sig_a, sig_b) == 1.0


def test_different_texts_have_lower_minhash_similarity() -> None:
    minhasher = MinHasher(num_hashes=64)
    text_a = "the quick brown fox jumps over the lazy dog"
    text_b = "database indexing strategies improve query latency"

    sig_a = minhasher.signature(char_ngrams(text_a, ngram_size=4))
    sig_b = minhasher.signature(char_ngrams(text_b, ngram_size=4))

    assert MinHasher.similarity(sig_a, sig_b) < 0.4
