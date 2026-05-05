# 🔍 PlagiaScope – Plagiarism Detection System

An end-to-end plagiarism detection system using NLP, TF-IDF, Cosine Similarity, and Jaccard analysis — built with Python (Flask) and a modern web UI.

---

## 📁 Project Structure

```
plagiarism_detector/
├── backend/
│   ├── plagiarism_engine.py   # Core NLP engine (no external NLP deps)
│   └── app.py                 # Flask REST API server
├── frontend/
│   └── index.html             # Full web UI (single file)
├── uploads/                   # Temporary uploaded files
├── reports/                   # Saved JSON reports
├── requirements.txt           # Python dependencies
├── test_engine.py             # CLI tests (run without server)
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
cd plagiarism_detector
pip install -r requirements.txt
```

### 2. Run the engine tests (no server needed)
```bash
python test_engine.py
```

### 3. Start the Flask server
```bash
python backend/app.py
```

### 4. Open the UI
Visit **http://localhost:5000** in your browser.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/check` | Check plain text |
| POST | `/api/upload` | Upload & check a file |
| GET | `/api/report/<id>` | Retrieve saved report |
| GET | `/api/corpus` | List source documents |
| GET | `/api/health` | Server health check |

### Example: Check text via curl
```bash
curl -X POST http://localhost:5000/api/check \
  -H "Content-Type: application/json" \
  -d '{"text": "Natural language processing is a subfield of artificial intelligence."}'
```

### Example: Upload a file
```bash
curl -X POST http://localhost:5000/api/upload \
  -F "file=@my_essay.txt"
```

---

## ⚙️ How It Works

### Pipeline
```
Input Text
    │
    ▼
Text Preprocessing
  - Lowercase, remove punctuation
  - Stopword removal
  - Stemming
    │
    ▼
Feature Extraction
  - TF-IDF vectors
  - Token sets (Jaccard)
    │
    ▼
Similarity Engine
  - Cosine Similarity (70% weight)
  - Jaccard Similarity (30% weight)
    │
    ▼
Sentence-Level Matching
  - Highlight matched passages
    │
    ▼
Plagiarism Score & Report
  - 0–20%  : Low
  - 20–50% : Moderate
  - 50%+   : High
```

### Algorithms
- **TF-IDF**: Weighs term importance across documents
- **Cosine Similarity**: Measures document vector angle (primary metric)
- **Jaccard Similarity**: Token set overlap (secondary metric)
- **Combined Score**: `0.7 × cosine + 0.3 × jaccard`

---

## 🗂️ Supported File Formats
- `.txt` — Plain text (always supported)
- `.pdf` — Requires `PyPDF2` (installed via requirements)
- `.docx` — Requires `python-docx` (installed via requirements)

---

## 🔬 Edge Cases Handled
- Empty input → returns error message
- Unsupported file format → rejected with message
- Files with no extractable text → error returned
- Very short sentences → filtered from matching
- Overlapping matches → best match per sentence shown
- Large documents → handled via efficient token processing

---

## 🧪 Running Tests
```bash
python test_engine.py
```
Tests:
1. High-similarity NLP text
2. Identical text (expects ≥90%)
3. Unrelated text (expects Low)
4. Empty input (expects error)

---

## 🔮 Future Enhancements
- Semantic similarity via sentence-transformers
- Real-time web crawling for external source matching
- User authentication and report history
- Multi-language support
- Batch document processing
- Export reports as PDF
