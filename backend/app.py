"""
Plagiarism Detection System - Flask API Server
Run: python app.py
"""

import os
import json
import uuid
import re
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ── local engine ──────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(__file__))
from plagiarism_engine import analyze_plagiarism

# ── optional file parsers ─────────────────────
try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

try:
    from docx import Document as DocxDocument
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False

# ─────────────────────────────────────────────
app = Flask(__name__, static_folder="../frontend", static_url_path="")
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "..", "uploads")
REPORTS_FOLDER = os.path.join(os.path.dirname(__file__), "..", "reports")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)

# ── Built-in sample corpus ─────────────────────
SAMPLE_CORPUS = [
    {
        "title": "Introduction to Machine Learning",
        "content": (
            "Machine learning is a subset of artificial intelligence that enables systems to "
            "learn and improve from experience without being explicitly programmed. It focuses "
            "on developing computer programs that can access data and use it to learn for themselves. "
            "The process begins with observations or data, such as examples, direct experience, or "
            "instruction, to look for patterns in data and make better decisions in the future."
        )
    },
    {
        "title": "Natural Language Processing Overview",
        "content": (
            "Natural language processing is a subfield of linguistics, computer science, and artificial "
            "intelligence concerned with the interactions between computers and human language. It focuses "
            "on how to program computers to process and analyze large amounts of natural language data. "
            "Challenges in NLP frequently involve speech recognition, natural language understanding, and "
            "natural language generation. Text preprocessing involves tokenization, removing stopwords, "
            "stemming, and lemmatization to clean and normalize text data."
        )
    },
    {
        "title": "Plagiarism in Academic Writing",
        "content": (
            "Plagiarism is the act of presenting another person's work, ideas, or words as your own without "
            "proper attribution. In academic settings, plagiarism is considered a serious offense that can "
            "lead to severe consequences. It includes copying text verbatim, paraphrasing without citation, "
            "and self-plagiarism. Automated plagiarism detection systems use algorithms to compare submitted "
            "documents against a database of existing works to identify similarities."
        )
    },
    {
        "title": "Text Similarity Algorithms",
        "content": (
            "Cosine similarity measures the cosine of the angle between two non-zero vectors in a "
            "multi-dimensional space. It is widely used in text mining and information retrieval. "
            "The Jaccard similarity coefficient measures similarity between finite sample sets, defined "
            "as the size of the intersection divided by the size of the union of two sets. TF-IDF stands "
            "for Term Frequency-Inverse Document Frequency, a numerical statistic that reflects how "
            "important a word is to a document in a collection or corpus."
        )
    },
    {
        "title": "Data Science and Python",
        "content": (
            "Python is a widely used programming language in data science and machine learning. "
            "Libraries such as NumPy, pandas, scikit-learn, and TensorFlow have made it the dominant "
            "language for data analysis. Python supports multiple programming paradigms and has a large "
            "standard library. Data preprocessing, feature extraction, model training and evaluation are "
            "key steps in any machine learning pipeline."
        )
    },
    {
        "title": "Deep Learning and Neural Networks",
        "content": (
            "Deep learning is part of a broader family of machine learning methods based on artificial "
            "neural networks with representation learning. Learning can be supervised, semi-supervised or "
            "unsupervised. Deep learning architectures such as convolutional neural networks, recurrent "
            "neural networks, and transformers have been applied to fields including computer vision, "
            "natural language processing, speech recognition, and audio recognition."
        )
    },
    {
        "title": "Web Scraping Techniques",
        "content": (
            "Web scraping is a technique used to extract large amounts of data from websites where the "
            "data is extracted and saved to a local file in your computer or to a database in table format. "
            "Python libraries like BeautifulSoup and Scrapy are popular tools for web scraping. "
            "It is important to check the terms of service of any website before scraping it."
        )
    },
    {
        "title": "Academic Integrity and Ethics",
        "content": (
            "Academic integrity refers to the commitment to honest and ethical behavior in academic "
            "work. It includes honesty, trust, fairness, respect and responsibility. Violations include "
            "cheating, plagiarism, fabrication, deception, sabotage and other behaviors that undermine "
            "the learning process. Universities and institutions use plagiarism detection software to "
            "maintain academic integrity standards."
        )
    }
]


def extract_text_from_file(file_path: str, filename: str) -> str:
    """Extract plain text from TXT, PDF, or DOCX."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    elif ext == ".pdf" and PDF_SUPPORT:
        text = []
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text.append(page.extract_text() or "")
        return "\n".join(text)
    elif ext == ".docx" and DOCX_SUPPORT:
        doc = DocxDocument(file_path)
        return "\n".join(p.text for p in doc.paragraphs)
    else:
        # Try reading as plain text
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/check", methods=["POST"])
def check_text():
    """Check plain text for plagiarism."""
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "No text provided"}), 400

    query_text = data["text"].strip()
    if not query_text:
        return jsonify({"error": "Text is empty"}), 400

    # Use custom corpus if provided, else sample corpus
    corpus = data.get("corpus") or SAMPLE_CORPUS

    result = analyze_plagiarism(query_text, corpus)
    result["timestamp"] = datetime.now().isoformat()
    result["query_preview"] = query_text[:200] + ("..." if len(query_text) > 200 else "")

    # Save report
    report_id = str(uuid.uuid4())[:8]
    report_path = os.path.join(REPORTS_FOLDER, f"{report_id}.json")
    with open(report_path, "w") as f:
        json.dump(result, f, indent=2)
    result["report_id"] = report_id

    return jsonify(result)


@app.route("/api/upload", methods=["POST"])
def upload_file():
    """Upload a file and check it for plagiarism."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    allowed = {".txt", ".pdf", ".docx"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        return jsonify({"error": f"Unsupported format. Allowed: {', '.join(allowed)}"}), 400

    # Save file
    safe_name = f"{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(UPLOAD_FOLDER, safe_name)
    file.save(file_path)

    # Extract text
    try:
        text = extract_text_from_file(file_path, file.filename)
    except Exception as e:
        return jsonify({"error": f"Could not read file: {str(e)}"}), 500

    if not text.strip():
        return jsonify({"error": "File appears to be empty or unreadable."}), 400

    result = analyze_plagiarism(text, SAMPLE_CORPUS)
    result["timestamp"] = datetime.now().isoformat()
    result["source_file"] = file.filename
    result["query_preview"] = text[:200] + ("..." if len(text) > 200 else "")

    report_id = str(uuid.uuid4())[:8]
    report_path = os.path.join(REPORTS_FOLDER, f"{report_id}.json")
    with open(report_path, "w") as f:
        json.dump(result, f, indent=2)
    result["report_id"] = report_id

    return jsonify(result)


@app.route("/api/report/<report_id>", methods=["GET"])
def get_report(report_id):
    """Retrieve a saved report by ID."""
    # Sanitize to prevent path traversal
    safe_id = re.sub(r'[^a-zA-Z0-9\-]', '', report_id)
    report_path = os.path.join(REPORTS_FOLDER, f"{safe_id}.json")
    if not os.path.exists(report_path):
        return jsonify({"error": "Report not found"}), 404
    with open(report_path) as f:
        return jsonify(json.load(f))


@app.route("/api/corpus", methods=["GET"])
def list_corpus():
    """List available source documents in the corpus."""
    return jsonify([{"title": d["title"]} for d in SAMPLE_CORPUS])


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "pdf_support": PDF_SUPPORT,
        "docx_support": DOCX_SUPPORT,
        "corpus_size": len(SAMPLE_CORPUS)
    })


# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  🔍 Plagiarism Detection System – Running")
    print("  URL: http://localhost:5000")
    print("=" * 55)
    app.run(debug=True, host="0.0.0.0", port=5000)
