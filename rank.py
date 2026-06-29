import os
import argparse
import json
import csv
import sys

# Add parent directory to path to import config and utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from utils.honeypot import is_honeypot
from utils.scoring import (
    extract_profile_text,
    semantic_expansion,
    evaluate_title_relevance,
    evaluate_experience_suitability,
    evaluate_company_history,
    evaluate_skills_match,
    evaluate_location_suitability,
    get_behavioral_modifier
)
from utils.reasoning import generate_reasoning

# Try importing SentenceTransformer for Neural Embeddings
HAS_NEURAL = False
try:
    from sentence_transformers import SentenceTransformer
    import torch
    HAS_NEURAL = True
except ImportError:
    pass

# Import scikit-learn for TF-IDF fallback
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Ideal JD query text representing requirements
JD_QUERY = (
    "Senior AI Engineer Founding Team. Deep technical depth in modern ML systems - "
    "embeddings, retrieval, ranking, LLMs, fine-tuning. Production experience with "
    "embeddings-based retrieval systems (sentence-transformers, OpenAI embeddings, BGE, E5) "
    "deployed to real users. Production experience with vector databases or hybrid search "
    "infrastructure - Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS. "
    "Strong Python code quality. Experience designing evaluation frameworks for ranking systems - "
    "NDCG, MRR, MAP, offline evaluation, A/B testing."
)

def compute_neural_similarities(candidate_texts, query_text, progress_callback=None):
    """
    Computes cosine similarity using SentenceTransformer on a small subset.
    """
    if not HAS_NEURAL:
        return None
    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
        query_emb = model.encode([query_text], show_progress_bar=False)
        
        total_texts = len(candidate_texts)
        if total_texts == 0:
            return []
            
        embeddings_list = []
        batch_size = 256
        
        for i in range(0, total_texts, batch_size):
            batch_texts = candidate_texts[i : i + batch_size]
            batch_embs = model.encode(batch_texts, show_progress_bar=False)
            embeddings_list.append(batch_embs)
            
            if progress_callback:
                progress_fraction = 0.8 + 0.15 * (min(i + batch_size, total_texts) / total_texts)
                progress_callback(
                    "Stage 2 (Neural Re-ranking)",
                    progress_fraction,
                    f"Generating neural embeddings: {min(i + batch_size, total_texts)}/{total_texts}..."
                )
                
        embeddings = np.vstack(embeddings_list)
        
        # Cosine similarity calculation
        dot_product = np.dot(embeddings, query_emb.T).squeeze()
        norm_cand = np.linalg.norm(embeddings, axis=1)
        norm_q = np.linalg.norm(query_emb)
        similarities = dot_product / (norm_cand * norm_q + 1e-8)
        
        if isinstance(similarities, np.ndarray):
            res = similarities.tolist()
            if not isinstance(res, list):
                return [res]
            return res
        else:
            return [float(similarities)]
    except Exception as e:
        print(f"Warning: Neural embedding similarity failed: {e}")
        return None

def rank_candidates(candidates_path, output_path, progress_callback=None):
    import time
    import heapq
    import math
    
    start_time = time.time()
    
    def update_progress(stage, progress, text):
        if progress_callback:
            progress_callback(stage, progress, text)
            
    # Calculate the file size for progress bar tracking
    total_bytes = os.path.getsize(candidates_path)
    
    # 0. Set up Vocabulary-restricted Analyzer from sklearn
    update_progress("Stage 1 (Setup)", 0.0, "Building vocabulary from Job Description query...")
    expanded_query = semantic_expansion(JD_QUERY)
    
    # We build the vectorizer analyzer to extract unigrams and bigrams
    temp_vec = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    analyze = temp_vec.build_analyzer()
    query_terms = set(analyze(expanded_query))
    
    query_tfs = {}
    for t in analyze(expanded_query):
        query_tfs[t] = query_tfs.get(t, 0) + 1
        
    # Pass 1: Vocabulary Document Frequency Calculation & Honeypot Filter
    df_counts = {t: 0 for t in query_terms}
    n_clean = 0
    skipped_honeypots = 0
    total_evaluated = 0
    bytes_read = 0
    
    # We will read line-by-line
    with open(candidates_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            bytes_read += len(line.encode('utf-8'))
            if not line.strip():
                continue
            total_evaluated += 1
            try:
                c = json.loads(line)
                
                # Check for Honeypot traps
                is_hp, hp_reason = is_honeypot(c)
                if is_hp:
                    skipped_honeypots += 1
                    continue
                    
                n_clean += 1
                
                # Compute terms in candidate text
                cand_text = extract_profile_text(c)
                expanded_text = semantic_expansion(cand_text)
                cand_terms = set(analyze(expanded_text))
                
                # Count document frequencies for query terms
                for t in query_terms:
                    if t in cand_terms:
                        df_counts[t] += 1
                        
            except Exception as e:
                print(f"Error parsing line {line_num} in Pass 1: {e}")
                
            # Periodically update progress
            if line_num % 1000 == 0:
                progress_fraction = 0.05 + 0.35 * (bytes_read / total_bytes)
                update_progress(
                    "Stage 1 (Pass 1/2)",
                    progress_fraction,
                    f"Analyzing vocabulary: {total_evaluated:,} candidates parsed, {skipped_honeypots:,} honeypots filtered..."
                )
                
    update_progress(
        "Stage 1 (Pass 1/2)",
        0.4,
        f"Vocabulary analysis complete. {total_evaluated:,} parsed, {skipped_honeypots:,} honeypots filtered."
    )
    
    if n_clean == 0:
        print("No candidates to rank.")
        return {
            "total_evaluated": total_evaluated,
            "clean_candidates": 0,
            "skipped_honeypots": skipped_honeypots,
            "elapsed_time": time.time() - start_time
        }
        
    # Calculate IDFs and Query TF-IDF Vector
    update_progress("Stage 1 (Setup)", 0.42, "Calculating Inverse Document Frequencies (IDF)...")
    idf = {}
    for t in query_terms:
        # scikit-learn style IDF formula: idf(t) = log((1 + n) / (1 + df(t))) + 1
        idf[t] = math.log((1 + n_clean) / (1 + df_counts[t])) + 1
        
    query_val = {}
    query_l2_norm_sq = 0.0
    for t in query_terms:
        tf_q = query_tfs.get(t, 0)
        if tf_q > 0:
            val = tf_q * idf[t]
            query_val[t] = val
            query_l2_norm_sq += val * val
    query_l2_norm = math.sqrt(query_l2_norm_sq)
    
    query_norm = {}
    if query_l2_norm > 0:
        for t, val in query_val.items():
            query_norm[t] = val / query_l2_norm
            
    # Pass 2: Score Calculation & Min-Heap Top 2,000 Selection
    K = 2000
    heap = []
    
    bytes_read = 0
    clean_processed = 0
    with open(candidates_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            bytes_read += len(line.encode('utf-8'))
            if not line.strip():
                continue
            try:
                c = json.loads(line)
                is_hp, _ = is_honeypot(c)
                if is_hp:
                    continue
                    
                clean_processed += 1
                
                # Compute heuristics
                title_s = evaluate_title_relevance(c)
                exp_s = evaluate_experience_suitability(c)
                company_m = evaluate_company_history(c)
                skill_s = evaluate_skills_match(c)
                loc_s = evaluate_location_suitability(c)
                behavior_m = get_behavioral_modifier(c)
                
                # Extract text for TF-IDF similarity
                cand_text = extract_profile_text(c)
                expanded_text = semantic_expansion(cand_text)
                cand_tokens = analyze(expanded_text)
                
                # Compute TF-IDF score
                cand_tfs = {}
                cand_l2_norm_sq = 0.0
                for t in cand_tokens:
                    if t in query_terms:
                        cand_tfs[t] = cand_tfs.get(t, 0) + 1
                        
                cand_val = {}
                for t, tf in cand_tfs.items():
                    val = tf * idf[t]
                    cand_val[t] = val
                    cand_l2_norm_sq += val * val
                cand_l2 = math.sqrt(cand_l2_norm_sq)
                
                tf_score = 0.0
                if cand_l2 > 0:
                    for t, val in cand_val.items():
                        if t in query_norm:
                            tf_score += (val / cand_l2) * query_norm[t]
                            
                # Stage 1 combined score
                base_score = (
                    config.WEIGHT_SEMANTIC * tf_score +
                    config.WEIGHT_SKILLS * skill_s +
                    config.WEIGHT_EXPERIENCE * exp_s +
                    config.WEIGHT_LOCATION * loc_s
                )
                title_mult = 0.1 + 0.9 * title_s
                stage1_score = base_score * title_mult * company_m * behavior_m
                
                stage1_item = {
                    "candidate_id": c["candidate_id"],
                    "stage1_score": stage1_score,
                    "tfidf_score": tf_score,
                    "skills_score": skill_s,
                    "exp_score": exp_s,
                    "loc_score": loc_s,
                    "title_score": title_s,
                    "company_score": company_m,
                    "behavior_modifier": behavior_m,
                    "candidate_text": cand_text,
                    "candidate_raw": c
                }
                
                if len(heap) < K:
                    heapq.heappush(heap, (stage1_score, c["candidate_id"], stage1_item))
                else:
                    if stage1_score > heap[0][0]:
                        heapq.heappushpop(heap, (stage1_score, c["candidate_id"], stage1_item))
                        
            except Exception as e:
                print(f"Error parsing line {line_num} in Pass 2: {e}")
                
            if clean_processed % 1000 == 0:
                progress_fraction = 0.45 + 0.35 * (bytes_read / total_bytes)
                update_progress(
                    "Stage 1 (Pass 2/2)",
                    progress_fraction,
                    f"Retrieving top candidates: {clean_processed:,}/{n_clean:,} evaluated..."
                )
                
    update_progress("Stage 1 (Pass 2/2)", 0.80, "Stage 1 candidate recall complete.")
    
    sorted_stage1 = [item[2] for item in heap]
    sorted_stage1.sort(key=lambda x: (-x["stage1_score"], x["candidate_id"]))
    
    K_actual = len(sorted_stage1)
    neural_scores = None
    if HAS_NEURAL and K_actual > 0:
        update_progress("Stage 2 (Neural Re-ranking)", 0.81, f"Loading SentenceTransformer and re-ranking top {K_actual} candidates...")
        top_k_texts = [item["candidate_text"] for item in sorted_stage1]
        neural_scores = compute_neural_similarities(top_k_texts, JD_QUERY, progress_callback=progress_callback)
        
    update_progress("Stage 3 (Scoring)", 0.96, "Computing final hybrid scores...")
    final_scored = []
    for pos, item in enumerate(sorted_stage1):
        c = item["candidate_raw"]
        
        if neural_scores is not None:
            sem = neural_scores[pos]
        else:
            sem = item["tfidf_score"]
            
        skill = item["skills_score"]
        exp = item["exp_score"]
        loc = item["loc_score"]
        title = item["title_score"]
        company_mult = item["company_score"]
        behavior_mult = item["behavior_modifier"]
        
        base_score = (
            config.WEIGHT_SEMANTIC * sem +
            config.WEIGHT_SKILLS * skill +
            config.WEIGHT_EXPERIENCE * exp +
            config.WEIGHT_LOCATION * loc
        )
        title_mult = 0.1 + 0.9 * title
        final_score = base_score * title_mult * company_mult * behavior_mult
        rounded_score = round(float(final_score), 4)
        
        final_scored.append({
            "candidate_id": c["candidate_id"],
            "score": rounded_score,
            "candidate_raw": c
        })
        
    final_scored.sort(key=lambda x: (-x["score"], x["candidate_id"]))
    
    top_100 = final_scored[:100]
    
    update_progress("Stage 3 (Reasoning)", 0.98, f"Writing top {len(top_100)} candidates to CSV and generating explanations...")
    with open(output_path, 'w', encoding='utf-8', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        
        for rank_idx, item in enumerate(top_100, 1):
            cid = item["candidate_id"]
            score = item["score"]
            raw_c = item["candidate_raw"]
            
            reasoning = generate_reasoning(raw_c, rank_idx, score)
            writer.writerow([cid, rank_idx, f"{score:.4f}", reasoning])
            
    elapsed_time = time.time() - start_time
    update_progress("Complete", 1.0, f"Successfully ranked candidates in {elapsed_time:.1f}s.")
    
    return {
        "total_evaluated": total_evaluated,
        "clean_candidates": n_clean,
        "skipped_honeypots": skipped_honeypots,
        "elapsed_time": elapsed_time
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Redrob Candidate Ranking Pipeline")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--out", required=True, help="Path to write the submission.csv")
    args = parser.parse_args()
    
    rank_candidates(args.candidates, args.out)
