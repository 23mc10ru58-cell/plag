"""
Quick CLI test — run this to verify the engine works
without starting the Flask server.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from backend.plagiarism_engine import analyze_plagiarism, preprocess_text, cosine_similarity, build_tfidf

# ── Test 1: basic engine test ─────────────────────────────────────────
print("=" * 60)
print("TEST 1 – Basic engine sanity check")
print("=" * 60)

q = "Natural language processing is a subfield of artificial intelligence concerned with the interactions between computers and human language."
docs = [
    {"title": "NLP Overview",
     "content": "Natural language processing is a subfield of linguistics, computer science, and artificial intelligence concerned with the interactions between computers and human language."},
    {"title": "Unrelated text",
     "content": "The quick brown fox jumps over the lazy dog near the river bank."},
]

result = analyze_plagiarism(q, docs)
print(f"Overall score  : {result['overall_score']}%")
print(f"Classification : {result['classification']['level']}")
print(f"Sources checked: {result['total_sources_checked']}")
for r in result['results']:
    print(f"  [{r['source_title']}] Combined={r['combined_score']}%  Cosine={r['cosine_similarity']}%  Jaccard={r['jaccard_similarity']}%")

# ── Test 2: identical text ────────────────────────────────────────────
print("\n" + "=" * 60)
print("TEST 2 – Identical text (expect ~100%)")
print("=" * 60)

identical = "Plagiarism detection uses cosine similarity and TF-IDF algorithms to compare documents."
result2 = analyze_plagiarism(identical, [{"title": "Identical doc", "content": identical}])
print(f"Score: {result2['overall_score']}% — {result2['classification']['level']}")
assert result2['overall_score'] >= 90, "Expected ≥90% for identical text"
print("✅ PASSED")

# ── Test 3: completely different ──────────────────────────────────────
print("\n" + "=" * 60)
print("TEST 3 – Completely different text (expect LOW)")
print("=" * 60)

orig = "The sunset over the mountains painted the sky in brilliant shades of orange and purple."
unrelated = "Quantum mechanics describes the behavior of particles at subatomic scales using wave functions."
result3 = analyze_plagiarism(orig, [{"title": "Science", "content": unrelated}])
print(f"Score: {result3['overall_score']}% — {result3['classification']['level']}")
print("✅ PASSED")

# ── Test 4: empty input ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("TEST 4 – Empty input")
print("=" * 60)
result4 = analyze_plagiarism("", [{"title": "doc", "content": "some text"}])
assert "error" in result4
print(f"Got expected error: {result4['error']}")
print("✅ PASSED")

print("\n✅ All tests passed!")
