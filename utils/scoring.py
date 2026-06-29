import re
from datetime import datetime
from config import config

# Reference date for time calculations
REFERENCE_DATE = datetime(2026, 6, 25)

def parse_date(date_str):
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return None

def clean_text(text):
    if not text:
        return ""
    # Lowercase and clean special chars
    return re.sub(r'\s+', ' ', text.strip().lower())

def extract_profile_text(c):
    """
    Extracts and compiles a text representation of the candidate's profile for semantic matching.
    """
    profile = c.get("profile", {})
    headline = profile.get("headline", "")
    summary = profile.get("summary", "")
    current_title = profile.get("current_title", "")
    
    career_history = c.get("career_history", [])
    jobs_text = []
    for job in career_history:
        title = job.get("title", "")
        company = job.get("company", "")
        desc = job.get("description", "")
        jobs_text.append(f"{title} at {company}. {desc}")
        
    edu_text = []
    education = c.get("education", [])
    for edu in education:
        deg = edu.get("degree", "")
        field = edu.get("field_of_study", "")
        inst = edu.get("institution", "")
        edu_text.append(f"{deg} in {field} from {inst}")
        
    skills_text = ", ".join([s.get("name", "") for s in c.get("skills", [])])
    
    full_text = f"Headline: {headline}. Summary: {summary}. Current Role: {current_title}. Experience: {' | '.join(jobs_text)}. Education: {' | '.join(edu_text)}. Skills: {skills_text}."
    return clean_text(full_text)

def semantic_expansion(text):
    """
    Performs synonym/concept expansion to bridge the vocabulary gap.
    Maps technical synonyms to standardized concepts.
    """
    expanded = [text]
    
    # 1. Embeddings & Dense Retrieval
    if any(k in text for k in ["embeddings", "sentence-transformers", "dense retrieval", "dense vector", "bge", "e5", "semantic search"]):
        expanded.append("embeddings-based retrieval systems dense retrieval representation learning neural search")
        
    # 2. Vector DBs & Indexing
    if any(k in text for k in ["vector database", "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "faiss", "vector db"]):
        expanded.append("vector databases indexing hybrid search nearest neighbor search similarity search index refresh")
        
    # 3. LLMs & Fine-tuning
    if any(k in text for k in ["fine-tuning", "lora", "qlora", "peft", "sft", "rlhf", "llama", "llm", "large language model"]):
        expanded.append("llm fine-tuning parameter-efficient fine-tuning instruction tuning generative ai")
        
    # 4. Search, Retrieval & Recommendation (NLP / IR)
    if any(k in text for k in ["search engine", "ranking system", "recommendation system", "retrieval-augmented generation", "rag", "matching system", "information retrieval"]):
        expanded.append("evaluation frameworks ndcg mrr map offline benchmarking ranking recommendation matching scale retrieval-augmented generation rag")
        
    # 5. Learning to Rank
    if any(k in text for k in ["learning to rank", "xgboost", "lightgbm", "ltr", "ranking model", "gradient boosting"]):
        expanded.append("learning-to-rank models ranking algorithms pairwise ranking listwise ranking")
        
    # 6. Big Data & Pipelines
    if any(k in text for k in ["spark", "pyspark", "kafka", "airflow", "data pipeline", "data engineering", "streaming"]):
        expanded.append("distributed systems large-scale inference spark scale data pipeline backend engineering")

    return " ".join(expanded)

def evaluate_title_relevance(c):
    """
    Evaluates title suitability based on current and past roles.
    Strongly filters for AI/ML/Software/Backend backgrounds and penalizes administrative/marketing/sales/HR.
    """
    profile = c.get("profile", {})
    current_title = clean_text(profile.get("current_title", ""))
    headline = clean_text(profile.get("headline", ""))
    
    # Check current title & headline for exclusions
    exclusions = ["marketing", "hr ", "human resources", "recruiter", "accountant", "graphic", "civil", "operations manager", "customer support", "sales", "finance", "content writer", "copywriter"]
    for ex in exclusions:
        if ex in current_title or ex in headline:
            return 0.0  # Mismatch
            
    # Perfect engineering titles
    perfect_keywords = ["ai engineer", "machine learning", "ml engineer", "nlp engineer", "search engineer", "retrieval engineer", "applied ml", "nlp scientist", "applied scientist"]
    for kw in perfect_keywords:
        if kw in current_title or kw in headline:
            return 1.0
            
    # Good engineering titles
    good_keywords = ["backend engineer", "software engineer", "data engineer", "systems engineer", "mlops", "tech lead", "architect", "developer"]
    for kw in good_keywords:
        if kw in current_title or kw in headline:
            return 0.8
            
    # Intermediate technical/managerial roles
    if "project manager" in current_title or "product manager" in current_title or "analyst" in current_title:
        return 0.4
        
    return 0.2

def evaluate_experience_suitability(c):
    """
    Evaluates years of experience fit, targeting the 5-9 year sweet spot.
    """
    profile = c.get("profile", {})
    exp = profile.get("years_of_experience", 0.0)
    
    # Target range: 5 to 9
    if config.TARGET_EXP_MIN <= exp <= config.TARGET_EXP_MAX:
        if config.SWEET_SPOT_MIN <= exp <= config.SWEET_SPOT_MAX:
            return 1.0  # Perfect sweet spot
        return 0.9      # Within target band
    elif exp < config.TARGET_EXP_MIN:
        if exp >= 4.0:
            return 0.7  # Just below target
        elif exp >= 2.0:
            return 0.4
        return 0.1      # Too junior
    else:  # exp > TARGET_EXP_MAX
        if exp <= 12.0:
            return 0.8  # Slightly over-experienced, but acceptable if hands-on
        return 0.5      # Too senior/management track

def evaluate_company_history(c):
    """
    Evaluates whether the candidate worked ONLY in consulting/service firms (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini).
    Prioritizes candidates with product company experience.
    """
    career_history = c.get("career_history", [])
    if not career_history:
        return 0.5
        
    total_jobs = len(career_history)
    consulting_jobs = 0
    current_is_consulting = False
    
    for idx, job in enumerate(career_history):
        company = clean_text(job.get("company", ""))
        is_consulting = False
        for consult in config.CONSULTING_COMPANIES:
            if consult in company:
                is_consulting = True
                break
                
        if is_consulting:
            consulting_jobs += 1
            if job.get("is_current", False) or idx == 0:
                current_is_consulting = True
                
    # If worked ONLY at consulting companies
    if consulting_jobs == total_jobs:
        return 0.1  # Severe penalty
    elif current_is_consulting:
        return 0.7  # Moderate penalty, but ok since they have product experience in history
    else:
        return 1.0  # Pure product company track

def evaluate_skills_match(c):
    """
    Computes candidate skills score against required and preferred skills.
    Incorporate proficiency and duration.
    """
    candidate_skills = c.get("skills", [])
    if not candidate_skills:
        return 0.0
        
    # Map candidate skill names for quick lookup
    cand_skill_map = {}
    for s in candidate_skills:
        name = s.get("name", "").lower().strip()
        prof = s.get("proficiency", "beginner").lower()
        dur = s.get("duration_months", 0)
        cand_skill_map[name] = {"proficiency": prof, "duration_months": dur}
        
    # Proficiency weights
    prof_weights = {"expert": 1.0, "advanced": 0.8, "intermediate": 0.6, "beginner": 0.3}
    
    # 1. Required Skills Score
    req_matches = 0
    req_max_score = len(config.REQUIRED_SKILLS)
    for skill_category, keywords in config.REQUIRED_SKILLS.items():
        cat_match = 0.0
        for kw in keywords:
            # Check if keyword matches a candidate skill name
            for cand_skill, info in cand_skill_map.items():
                if kw in cand_skill or cand_skill in kw:
                    # Calculate score for this match
                    prof_factor = prof_weights.get(info["proficiency"], 0.3)
                    dur_factor = min(1.0, info["duration_months"] / 24.0) if info["duration_months"] > 0 else 0.5
                    score = prof_factor * dur_factor
                    cat_match = max(cat_match, score)
        req_matches += cat_match
        
    req_score = req_matches / req_max_score if req_max_score > 0 else 0.0
    
    # 2. Preferred Skills Score
    pref_matches = 0
    pref_max_score = len(config.PREFERRED_SKILLS)
    for skill_category, keywords in config.PREFERRED_SKILLS.items():
        cat_match = 0.0
        for kw in keywords:
            for cand_skill, info in cand_skill_map.items():
                if kw in cand_skill or cand_skill in kw:
                    prof_factor = prof_weights.get(info["proficiency"], 0.3)
                    dur_factor = min(1.0, info["duration_months"] / 12.0) if info["duration_months"] > 0 else 0.5
                    score = prof_factor * dur_factor
                    cat_match = max(cat_match, score)
        pref_matches += cat_match
        
    pref_score = pref_matches / pref_max_score if pref_max_score > 0 else 0.0
    
    # Combine required (70%) and preferred (30%)
    return 0.7 * req_score + 0.3 * pref_score

def evaluate_location_suitability(c):
    """
    Evaluates location fitness, preferring Pune/Noida or Tier-1 cities with relocation willingness.
    """
    profile = c.get("profile", {})
    location = clean_text(profile.get("location", ""))
    country = clean_text(profile.get("country", ""))
    willing_to_relocate = c.get("redrob_signals", {}).get("willing_to_relocate", False)
    
    # Check if outside India
    if country and country != "india" and "india" not in location:
        # Check if they are in India but country field is wrong or check location string
        is_indian_city = False
        for city in config.PREFERRED_CITIES + config.OTHER_TIER1_CITIES:
            if city in location:
                is_indian_city = True
                break
        if not is_indian_city:
            return 0.1  # Down-weight foreign candidates (no visa sponsorship)
            
    # Check for direct location matches (Pune or Noida)
    for preferred in config.PREFERRED_CITIES:
        if preferred in location:
            return 1.0
            
    # Check for other Tier-1 cities
    for tier1 in config.OTHER_TIER1_CITIES:
        if tier1 in location:
            if willing_to_relocate:
                return 0.9  # Good match since they are willing to relocate
            return 0.5      # Static in another tier-1 city
            
    # General India relocation willing
    if willing_to_relocate:
        return 0.7
        
    return 0.3

def get_behavioral_modifier(c):
    """
    Computes a multiplier between [0.2, 1.1] based on platform activity, responsiveness, and availability.
    """
    signals = c.get("redrob_signals", {})
    modifier = 1.0
    
    # 1. Last Active Date Recency
    last_active_str = signals.get("last_active_date")
    last_active = parse_date(last_active_str)
    if last_active:
        days_inactive = (REFERENCE_DATE - last_active).days
        if days_inactive > 180:  # > 6 months
            modifier -= 0.3
        elif days_inactive > 90:  # > 3 months
            modifier -= 0.15
        elif days_inactive < 30:  # < 1 month
            modifier += 0.05
            
    # 2. Recruiter Response Rate
    response_rate = signals.get("recruiter_response_rate", 1.0)
    if response_rate < 0.15:
        modifier -= 0.35
    elif response_rate < 0.40:
        modifier -= 0.15
    elif response_rate > 0.80:
        modifier += 0.05
        
    # 3. Open to Work Flag
    if signals.get("open_to_work_flag", False):
        modifier += 0.05
        
    # 4. Notice Period
    notice_days = signals.get("notice_period_days", 90)
    if notice_days <= 30:
        modifier += 0.05
    elif notice_days > 90:
        modifier -= 0.15
        
    # 5. Connection count and endorsements
    connections = signals.get("connection_count", 0)
    if connections > 200:
        modifier += 0.02
        
    # 6. Verified contact info
    if signals.get("verified_email", False):
        modifier += 0.01
    if signals.get("verified_phone", False):
        modifier += 0.01
    if signals.get("linkedin_connected", False):
        modifier += 0.01
        
    # 7. Interview completion rate
    icr = signals.get("interview_completion_rate", 1.0)
    if icr < 0.50:
        modifier -= 0.20
        
    # Clip the modifier bounds
    return max(config.MIN_BEHAVIORAL_MODIFIER, min(config.MAX_BEHAVIORAL_MODIFIER, modifier))
