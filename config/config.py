import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "India_runs_data_and_ai_challenge", "India_runs_data_and_ai_challenge")

CANDIDATES_PATH = os.path.join(DATA_DIR, "candidates.jsonl")
SAMPLE_CANDIDATES_PATH = os.path.join(DATA_DIR, "sample_candidates.json")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "models", "candidate_embeddings.npz")
EMBEDDINGS_IDS_PATH = os.path.join(BASE_DIR, "models", "candidate_ids.txt")

# Weights for Hybrid Ranking (Configurable)
WEIGHT_SEMANTIC = 0.35      # Context/JD similarity
WEIGHT_SKILLS = 0.30        # Skill inventory match
WEIGHT_EXPERIENCE = 0.20    # Target years of experience fit
WEIGHT_LOCATION = 0.15      # Location & relocation fit

# Behavioral Multipliers (Engagement/Availability)
# Applied as a multiplier onto the base hybrid score: final_score = base_score * behavioral_modifier
# A perfectly available candidate has modifier = 1.0. Inactive/unresponsive candidates are penalized.
MIN_BEHAVIORAL_MODIFIER = 0.2
MAX_BEHAVIORAL_MODIFIER = 1.1

# Skills inventory definition from Job Description
REQUIRED_SKILLS = {
    # Core Skills
    "embeddings-based retrieval systems": ["embeddings", "retrieval", "sentence-transformers", "bge", "e5", "dense retrieval", "vector search"],
    "vector databases": ["vector database", "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "faiss"],
    "python": ["python", "pyspark"],
    "evaluation frameworks": ["ndcg", "mrr", "map", "eval", "ab testing", "evaluation", "offline evaluation"]
}

PREFERRED_SKILLS = {
    "llm fine-tuning": ["fine-tuning", "lora", "qlora", "peft", "sft", "rlhf"],
    "learning-to-rank": ["learning to rank", "xgboost", "lightgbm", "ltr", "ranking model"],
    "hr-tech / marketplace": ["hr-tech", "hrtech", "recruiting tech", "talent intelligence", "marketplace"],
    "distributed systems / scale": ["distributed systems", "large-scale inference", "scale", "optimization", "spark", "kubernetes"]
}

# Exclusion Companies (Consulting/Service providers ONLY)
CONSULTING_COMPANIES = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "tata consultancy services", "wipro technologies", "infosys limited"
]

# Preferred Cities from JD
PREFERRED_CITIES = ["pune", "noida", "delhi ncr", "delhi", "gurgaon", "ghaziabad", "faridabad"]
OTHER_TIER1_CITIES = ["hyderabad", "mumbai", "bangalore", "bengaluru", "chennai", "kolkata"]

# Target Experience range
TARGET_EXP_MIN = 5.0
TARGET_EXP_MAX = 9.0
SWEET_SPOT_MIN = 6.0
SWEET_SPOT_MAX = 8.0
