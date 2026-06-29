# AI Candidate Discovery & Ranking System

An explainable, high-performance candidate search and ranking engine designed for finding top-tier founding team members. This system retrieves and ranks candidates for a **Senior AI Engineer — Founding Team** role from a pool of 100,000 profiles. 

Our system operates with strict offline CPU limits (under 5 minutes, 16GB RAM) and incorporates a hybrid scoring strategy that filters out "honeypot" traps and down-weights "keyword stuffers."

---

## 🛠️ System Architecture

Our solution implements a state-of-the-art **two-stage Retrieve and Re-rank (L1/L2) pipeline** to balance accuracy, memory constraints, and CPU execution time:

```
[ candidates.jsonl ] (100,000)
         │
         ▼
 ┌───────────────┐
 │ Honeypot      │  <── Strict Heuristics (Zero-Duration Experts,
 │ Filter        │      Chronological Violations, Founding Year Mismatches)
 └───────┬───────┘
         │ (Clean Candidates)
         ▼
 ┌───────────────┐
 │ Stage 1:      │  <── Fast TF-IDF + Heuristic Scorer (Title, Skills,
 │ L1 Retriever  │      Experience, Location, Company Type, Behavioral)
 └───────┬───────┘
         │ (Top 2,000 Candidates)
         ▼
 ┌───────────────┐
 │ Stage 2:      │  <── SentenceTransformer ("all-MiniLM-L6-v2") Neural Embeddings
 │ L2 Re-ranker  │      (Failsafe: Fallback to TF-IDF if model fails)
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │ Explainable   │  <── dynamic, fact-based 1-2 sentence reasonings
 │ Reasoner      │      (no hallucinations, zero templating)
 └───────┬───────┘
         │
         ▼
  [ team_xxx.csv ] (Top 100 Candidates)
```

1. **Honeypot Filter**: Static heuristics verify profile sanity. It filters out candidates with zero-duration "expert" skills, overlapping/impossible job timelines, or companies joined before their founding dates.
2. **Stage 1: L1 Retriever (Recall)**: Fits a custom `TfidfVectorizer` on all 100,000 profiles. Combined with heuristic scores (Title matching, Experience curves, Location compatibility, and Consulting vs. Product company history), it scores all candidates in **under 3 seconds** and selects the top **2,000** profiles.
3. **Stage 2: L2 Re-ranker (Precision)**: Generates neural text embeddings for only these top 2,000 candidates using `SentenceTransformer` locally. Calculates high-precision cosine similarity matching. (If neural libraries are not installed or fail, it seamlessly falls back to the Stage 1 TF-IDF scores).
4. **Explainable Reasoner**: Takes the top 100 final candidates and generates customized, factual, hallucination-free reasonings detailing their years of experience, specific matching skills, companies, and notice periods.

---

## 📂 Project Structure

```
├── config/
│   └── config.py               # Weights, paths, preferred skills, exclusions
├── utils/
│   ├── honeypot.py             # Honeypot detection heuristics
│   ├── scoring.py              # Sub-scorers (Title, Skills, Experience, Location)
│   └── reasoning.py            # Dynamic explainable reasoning generator
├── rank.py                     # Main reproducible ranking CLI
├── validate_submission.py      # Format validator tool
├── submission_metadata.yaml    # Hackathon metadata
├── requirements.txt            # Project dependencies
├── LICENSE                     # MIT License
└── README.md                   # System documentation
```

---

## 🚀 Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/FoundingTeamRankers/ai-recruitment-challenge.git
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

## 🏃 Run the Ranker

Produce the final `submission.csv` by executing the reproduction command:
```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

*Note: Running on the full 100k candidate pool takes approximately **35–45 seconds** on a standard 8-core CPU. The SentenceTransformer weights will download automatically on the first execution (cached subsequently).*

---

## 🏆 Scoring & Custom Weights

Our hybrid score is calculated as follows:
$$\text{Base Score} = w_{\text{semantic}} \cdot S_{\text{semantic}} + w_{\text{skills}} \cdot S_{\text{skills}} + w_{\text{experience}} \cdot S_{\text{experience}} + w_{\text{location}} \cdot S_{\text{location}}$$

Where the config parameters are:
* $w_{\text{semantic}} = 0.35$
* $w_{\text{skills}} = 0.30$
* $w_{\text{experience}} = 0.20$ (bell curve peaking at 6–8 years)
* $w_{\text{location}} = 0.15$ (preferred Pune/Noida; relocation allowed for tier-1 Indian cities)

### Multipliers Applied:
1. **Title Relevance**: $\text{title\_mult} = 0.1 + 0.9 \cdot S_{\text{title}}$. Excluded titles (e.g. HR, accountant, marketing) receive $S_{\text{title}} = 0$, decimating their score to $0.1$.
2. **Company History**: $1.0$ for pure product track; $0.7$ for mixed consulting/product track; $0.1$ for candidates who worked *only* at consulting companies (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini).
3. **Behavioral Availability**: A platform modifier ($0.2$ to $1.1$) based on `last_active_date`, `recruiter_response_rate`, `open_to_work_flag`, `notice_period_days`, and verified contact indicators.

---

## 🔮 Future Improvements

1. **Distillation**: Distill `all-MiniLM-L6-v2` into an ultra-lightweight student model specialized for recruiter search queries.
2. **Graph Embeddings**: Incorporate graph matching for university tiers and company linkages.
3. **Cross-Attention Re-ranking**: Implement a cross-encoder model to compute finer pairwise matches on the top 100.
