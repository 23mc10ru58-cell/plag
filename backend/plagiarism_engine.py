"""
Plagiarism Detection Engine
Core NLP processing and similarity detection module
"""

import re
import math
import json
from collections import Counter


# ─────────────────────────────────────────────
# STOPWORDS (built-in, no NLTK needed)
# ─────────────────────────────────────────────
STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","up","about","into","through","during","before","after",
    "is","are","was","were","be","been","being","have","has","had","do",
    "does","did","will","would","could","should","may","might","shall",
    "this","that","these","those","i","you","he","she","it","we","they",
    "me","him","her","us","them","my","your","his","its","our","their",
    "what","which","who","whom","when","where","why","how","all","each",
    "both","few","more","most","other","some","such","no","nor","not",
    "only","own","same","so","than","too","very","just","as","if","then",
    "there","here","also","can","any","its","s","t","re","ve","ll","d"
}

def preprocess_text(text: str) -> list:
    """Clean and tokenize text into word stems."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return tokens


def simple_stem(word: str) -> str:
    """Very lightweight stemmer (no external deps)."""
    for suffix in ("ing","tion","ness","ment","ful","less","able","ible",
                   "ous","ive","ize","ise","ed","er","est","ly","al","ic"):
        if word.endswith(suffix) and len(word) - len(suffix) > 3:
            return word[:-len(suffix)]
    return word


def get_stems(tokens: list) -> list:
    return [simple_stem(t) for t in tokens]


def build_tfidf(documents: list) -> list:
    """
    Compute TF-IDF vectors for a list of token lists.
    Returns list of dicts {term: tfidf_score}.
    """
    N = len(documents)
    df = Counter()
    for doc in documents:
        df.update(set(doc))

    tfidf_vectors = []
    for doc in documents:
        tf = Counter(doc)
        total = len(doc) or 1
        vec = {}
        for term, count in tf.items():
            tf_val = count / total
            idf_val = math.log((N + 1) / (df[term] + 1)) + 1
            vec[term] = tf_val * idf_val
        tfidf_vectors.append(vec)
    return tfidf_vectors


def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """Cosine similarity between two TF-IDF dicts."""
    common = set(vec_a) & set(vec_b)
    if not common:
        return 0.0
    dot = sum(vec_a[t] * vec_b[t] for t in common)
    mag_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    mag_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def jaccard_similarity(tokens_a: list, tokens_b: list) -> float:
    """Jaccard similarity between two token sets."""
    set_a, set_b = set(tokens_a), set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def get_sentences(text: str) -> list:
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def find_matching_sentences(query_text: str, source_text: str,
                             threshold: float = 0.4) -> list:
    """Return list of (query_sent, source_sent, score) above threshold."""
    q_sents = get_sentences(query_text)
    s_sents = get_sentences(source_text)
    matches = []

    all_sents = q_sents + s_sents
    all_tokens = [get_stems(preprocess_text(s)) for s in all_sents]
    if not any(all_tokens):
        return []

    tfidf_vecs = build_tfidf(all_tokens)
    q_vecs = tfidf_vecs[:len(q_sents)]
    s_vecs = tfidf_vecs[len(q_sents):]

    for qi, qv in enumerate(q_vecs):
        best_score = 0
        best_match = None
        for si, sv in enumerate(s_vecs):
            score = cosine_similarity(qv, sv)
            if score > best_score:
                best_score = score
                best_match = s_sents[si]
        if best_score >= threshold and best_match:
            matches.append({
                "query_sentence": q_sents[qi],
                "matched_sentence": best_match,
                "score": round(best_score * 100, 1)
            })
    return matches


def classify_plagiarism(score: float) -> dict:
    """Classify plagiarism level from 0–100 score."""
    if score < 20:
        return {"level": "Low", "color": "#22c55e", "icon": "✅",
                "message": "Content appears mostly original."}
    elif score < 50:
        return {"level": "Moderate", "color": "#f59e0b", "icon": "⚠️",
                "message": "Significant similarities found. Review recommended."}
    else:
        return {"level": "High", "color": "#ef4444", "icon": "🚨",
                "message": "High similarity detected. Likely plagiarism."}


def analyze_plagiarism(query_text: str, source_documents: list) -> dict:
    """
    Main analysis function.

    Args:
        query_text: The text to check.
        source_documents: List of dicts with keys 'title' and 'content'.

    Returns:
        Full analysis report as a dict.
    """
    if not query_text.strip():
        return {"error": "Empty input text."}
    if not source_documents:
        return {"error": "No source documents provided."}

    q_tokens = get_stems(preprocess_text(query_text))
    results = []
    max_score = 0.0

    for doc in source_documents:
        src_text = doc.get("content", "")
        src_tokens = get_stems(preprocess_text(src_text))

        # Build TF-IDF for query + this doc
        vecs = build_tfidf([q_tokens, src_tokens])
        cos_score = cosine_similarity(vecs[0], vecs[1])
        jac_score = jaccard_similarity(q_tokens, src_tokens)

        # Weighted combined score
        combined = round((cos_score * 0.7 + jac_score * 0.3) * 100, 1)
        matched_sents = find_matching_sentences(query_text, src_text)

        results.append({
            "source_title": doc.get("title", "Unknown Source"),
            "cosine_similarity": round(cos_score * 100, 1),
            "jaccard_similarity": round(jac_score * 100, 1),
            "combined_score": combined,
            "matched_sentences": matched_sents[:10],
            "match_count": len(matched_sents)
        })
        if combined > max_score:
            max_score = combined

    results.sort(key=lambda x: x["combined_score"], reverse=True)
    classification = classify_plagiarism(max_score)

    return {
        "overall_score": round(max_score, 1),
        "classification": classification,
        "total_sources_checked": len(source_documents),
        "sources_with_matches": sum(1 for r in results if r["combined_score"] > 10),
        "query_word_count": len(query_text.split()),
        "results": results
    }
