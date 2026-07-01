# AI Candidate Ranking System — Professional Presentation Slides
*Slide Deck Outline (Exportable to PDF)*

---

## Slide 1: Title Slide
* **Title**: Intelligent Candidate Discovery & Ranking System
* **Subtitle**: Finding the Perfect Senior AI Engineer (Founding Team)
* **Team / Participant**: Ayushi Dhimmar
* **Vibe**: Modern Recruiting Tech, Production-Oriented Systems, Offline Scalability

---

## Slide 2: Problem Statement
* **The Talent Acquisition Challenge**:
  * Recruiters rely on keyword-matching, which fails to distinguish between *actual competency* and *keyword stuffing* (e.g., a "Marketing Manager" listing NLP keywords).
  * Static profiles don't represent *availability* or *responsiveness* (e.g., inactive candidates who haven't logged in for 6 months).
  * Evaluation at scale requires strict compute and time constraints ($\le$ 5 mins CPU-only for 100,000 candidates).
* **The Goal**: Build an explainable, hybrid matching pipeline that integrates semantic meaning, domain history, and active platform behavioral signals.

---

## Slide 3: Dataset Anatomy & Insights
* **The Data Pool**:
  * **Size**: 100,000 candidate profiles (`candidates.jsonl`).
  * **Anonymized Profiles**: Headline, years of experience, current role, location.
  * **Career History**: Role descriptions, dates, duration, industry, company sizes.
  * **Education & Skills**: Degree, tiers, skill proficiencies, and durations.
  * **Redrob Signals**: 23 behavioral/engagement signals tracking responsiveness, email verification, and platform activity.
* **Traps & Honeypots**:
  * Contains ~80 honeypots with impossible dates or "zero-duration experts" designed to trigger over-indexing in simple keyword rankers.
  * Over-representation of service-company profiles and keyword stuffers.

---

## Slide 4: System Architecture
* **Two-Stage Retrieve and Re-rank (L1/L2) Pipeline**:
  * **Sanitization**: Heuristic Honeypot Filter rejects impossible profiles (0% honeypot rate in Top 100).
  * **Stage 1 (L1 Retriever)**: Custom TF-IDF vectorizer + multi-fact scoring engine scans all 100,000 profiles. Selects top 2,000 candidates in $\le$ 3 seconds.
  * **Stage 2 (L2 Re-ranker)**: Runs neural `SentenceTransformer` embeddings locally on the retrieved 2,000 profiles to compute high-precision semantic matching.
  * **Failsafe**: Fallback mechanism seamlessly switches to Stage 1 TF-IDF similarity if neural dependencies are unavailable.

---

## Slide 5: Feature Engineering
* **Title & Company Suitability**:
  * Strict title parsing (AI/ML Engineers = 1.0; General SWE = 0.8; HR/Marketing = 0.0).
  * Product-to-Consulting Ratio: Penalizes candidates who have *only* worked at consulting firms (TCS, Wipro, Infosys, etc.) while rewarding product company backgrounds.
* **Experience & Location Matching**:
  * Bell-curve score peaking at the 6–8 year target experience range.
  * Location score: Pune/Noida offices (1.0), Tier-1 Indian cities with relocation (0.9), outside India (0.1).

---

## Slide 6: Embedding Method
* **Sentence Transformers (`all-MiniLM-L6-v2`)**:
  * Converts consolidated candidate text blocks (headlines, summaries, role details) into 384-dimensional dense vectors.
  * Computes cosine similarity to the ideal JD requirements query.
* **Semantic Expansion Strategy**:
  * Appends standardized concepts (e.g. `_concept_vector_database_`) for synonymous terms ("Pinecone", "Milvus", "FAISS") to bridge the vocabulary gap.
  * Boosts keyword recall during the Stage 1 TF-IDF step.

---

## Slide 7: Ranking Algorithm
* **Hybrid Score Computation**:
  $$\text{Base Score} = 0.35 \cdot S_{\text{semantic}} + 0.30 \cdot S_{\text{skills}} + 0.20 \cdot S_{\text{experience}} + 0.15 \cdot S_{\text{location}}$$
* **Multiplicative Modifiers**:
  * **Title fit**: Destroys score of administrative/non-fitting candidates.
  * **Product track**: Filters out consulting-only resumes.
  * **Behavioral modifier**: Adjusts score between $0.2 \times$ and $1.1 \times$ based on active login, high recruiter response rate, and short notice periods.
* **Deterministic Tie-breaker**:
  * Scores rounded to 4 decimal places. Ties are broken in ascending order of `candidate_id`.

---

## Slide 8: Explainability & Reasoning
* **The "Black Box" Problem in AI Recruitment**:
  * Recruiters do not trust simple scores. They need clear, factual reasoning.
* **Factual Reasoning Generation**:
  * Constructs a 1-2 sentence description dynamically from candidates' profile data.
  * Details years of experience, current role, matched skills (e.g. Weaviate, Pinecone), and availability constraints (e.g. 60-day notice).
  * **Zero Hallucination Guarantee**: References only existing data fields in the profile.

---

## Slide 9: Output Example
* **Rank 1 Candidate (`CAND_0068351`)**:
  * **Score**: 0.8442
  * **Reasoning**:
    > "Founding-level candidate with 6.4 years of experience as a Lead AI Engineer at Sarvam AI. Strong production experience in Qdrant, Elasticsearch, Python directly matches our vector search and embeddings retrieval requirements. Immediate availability (sub-30 day notice) and strong platform engagement make them our top recommendation."
* **Rank 2 Candidate (`CAND_0018499`)**:
  * **Score**: 0.8440
  * **Reasoning**:
    > "Founding-level candidate with 7.2 years of experience as a Senior Machine Learning Engineer at Zomato. Strong production experience in Weaviate, Pinecone, Information Retrieval directly matches our vector search and embeddings retrieval requirements. Immediate availability (sub-30 day notice) and strong platform engagement make them our top recommendation."

---

## Slide 10: Key Challenges Overcome
* **CPU and Latency Constraints**:
  * Running a local transformer on 100,000 candidates takes 15+ minutes.
  * Overcame this by building the Retrieve-and-Re-rank framework, reducing CPU load to under 40 seconds.
* **Honeypot Traps**:
  * Hardcoded date validation, zero-duration checks, and regex founding year parsers filtered out all honeypots before scoring, achieving a 0% honeypot rate.
* **Formatting Ties**:
  * Resolved decimal-rounding tie-breaker issues to ensure 100% validator pass rate.

---

## Slide 11: Future Scope
* **Distillation & Quantization**:
  * Train an ONNX-optimized distilled student model to run local neural embeddings for all 100k candidates under 10 seconds.
* **Graph Neural Networks (GNN)**:
  * Embed university and company graphs to capture prestige metrics dynamically.
* **Cross-Encoder Re-ranking**:
  * Integrate cross-encoders for the top 100 candidates to refine the pairwise contextual relevance.

---

## Slide 12: Conclusion
* **Summary**:
  * Delivered a production-grade, modular, scalable Python candidate ranking system.
  * Reconciles deep NLP semantic match with real-world candidate availability signals.
  * Meets all strict CPU and memory constraints while avoiding synthetic data traps.
  * Explanations are factual, context-aware, and recruiter-friendly.
