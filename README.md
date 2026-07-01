# AI Candidate Discovery & Ranking System

An explainable candidate search and ranking engine designed for identifying suitable profiles for a **Senior AI Engineer — Founding Team** role. The system processes candidate profiles locally under offline CPU and memory constraints.

Our solution combines heuristic profile verification with a hybrid scoring architecture, incorporating semantic similarity, skill coverage, career experience curves, location compatibility, and candidate availability signals.

The project also includes an interactive Streamlit dashboard for uploading candidate datasets, monitoring the ranking pipeline, and reviewing ranked recommendations.

---

## ✨ Key Features

- **Two-stage Retrieve-and-Re-rank pipeline**: Efficiently filters large candidate pools.
- **Semantic candidate matching**: Utilizes Sentence Transformers for neural similarity matching.
- **TF-IDF based fast retrieval**: Instantly handles first-stage recall candidates.
- **Explainable candidate ranking**: Generates 100% factual and verifiable reasonings.
- **Honeypot profile detection**: Screens out chronological anomalies and zero-duration experts.
- **Interactive Streamlit dashboard**: Provides visual tools to upload pools, track progress, and inspect recommendations.
- **Offline execution**: Fully compatible with standard consumer CPU hardware.

---

## 📋 Project Overview

Recruiting for specialized engineering roles requires evaluating candidates beyond basic keyword matching. Resume keyword-stuffing and corrupt or inconsistent profile data often degrade traditional search outputs.

This project implements a candidate discovery pipeline that:
1. **Verifies Data Integrity**: Identifies and screens profiles with chronological timeline inconsistencies or conflicting skill claims.
2. **Performs Efficient Retrieval**: Uses a two-stage recall and re-ranking architecture to handle large candidate databases locally.
3. **Generates Explainable Justifications**: Produces verifiable, non-hallucinated explanations for top recommendations based strictly on candidate resume facts.

---

## 🛠️ Architecture

The system implements a two-stage Retrieve and Re-rank pipeline:

```
[ candidates.jsonl ]
         │
         ▼
 ┌───────────────┐
 │ Honeypot      │  <── Heuristic Validation (Zero-Duration Experts,
 │ Filter        │      Chronological Contradictions, Founding Dates)
 └───────┬───────┘
         │ (Validated Candidates)
         ▼
 ┌───────────────┐
 │ Stage 1:      │  <── TF-IDF Feature Extractor & Heuristic Scorer
 │ L1 Retriever  │      (Title, Skills, Experience, Location, Company History)
 └───────┬───────┘
         │ (Top Candidate Subsets)
         ▼
 ┌───────────────┐
 │ Stage 2:      │  <── SentenceTransformer ("all-MiniLM-L6-v2") Neural Embeddings
 │ L2 Re-ranker  │      (Failsafe fallback to TF-IDF if model is unavailable)
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │ Explainable   │  <── Fact-based 1-2 sentence justifications
 │ Reasoner      │      (Constructed directly from verified profile attributes)
 └───────┬───────┘
         │
         ▼
  [ submission.csv ] (Top 100 Candidates)
```

---

## 📸 Screenshots

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Ranking Results

![Results](screenshots/results.png)

---

## 📂 Folder Structure

```
├── config/
│   └── config.py               # Weights, paths, skills taxonomy, and exclusions
├── utils/
│   ├── honeypot.py             # Data sanity heuristics and honeypot detection
│   ├── scoring.py              # Sub-scorers (Title, Skills, Experience, Location)
│   └── reasoning.py            # Factual explanation generator
├── app.py                      # Interactive Streamlit dashboard
├── rank.py                     # Command-line execution script
├── submission_metadata.yaml    # Project submission metadata
├── requirements.txt            # Python package dependencies
├── LICENSE                     # MIT License
└── README.md                   # System documentation
```

---

## 🚀 Installation & Setup

**Requirements**

- Python 3.11 or later

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/AyushiDhimmar/ai-recruitment-challenge.git
   cd ai-recruitment-challenge
   ```

2. **Set up Virtual Environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏃 Running the Project

### Command-Line Execution
Run the ranking pipeline locally by executing:
```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```
*Note: Neural embedding weights will download automatically on the first execution when internet access is available, and run locally thereafter.*

### Streamlit Web Dashboard
Launch the interactive web interface:
```bash
streamlit run app.py
```

---

## 🔬 Methodology & Design Decisions

### 1. Hybrid Scoring Architecture
Candidates are scored using a weighted combination of semantic context and structural profile features:

| Component | Weight | Description |
| :--- | :---: | :--- |
| **Semantic Similarity** | 35% | Cosine similarity derived from dense vector embeddings (or TF-IDF fallback) |
| **Skills Match** | 30% | Coverage of core vector search, embeddings, Python, and evaluation frameworks |
| **Experience Fit** | 20% | Evaluates career duration against the target 5–9 year window |
| **Location Match** | 15% | Prioritizes target office cities (Pune/Noida) or willing relocation candidates |

### 2. Multipliers and Heuristic Filters
* **Title Alignment**: Applies strict filtering on administrative, marketing, or HR job titles.
* **Company Background**: Evaluates product company engineering experience against consulting-only histories.
* **Behavioral Multiplier**: Adjusts final score based on platform activity signals, recruiter response rates, and notice periods.

### 3. Explainability Engineering
Rather than relying on black-box generative outputs, justifications are constructed programmatically from verified candidate attributes (current title, current company, matched skills, notice period), ensuring 100% factual accuracy.

---

## 🔮 Future Improvements

1. **Model Quantization**: Quantize embedding models to ONNX runtime for enhanced execution speed.
2. **Graph Analysis**: Incorporate graph analysis to dynamically evaluate institutional and corporate prestige metrics.
3. **Cross-Encoder Fine-Tuning**: Implement cross-encoder models to re-rank the final candidate recommendations for fine-grained contextual relevance.

---

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.
