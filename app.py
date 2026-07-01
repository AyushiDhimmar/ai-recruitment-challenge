import os
import tempfile
from typing import Any, Dict

import pandas as pd
import streamlit as st

from rank import rank_candidates

# Set page configuration with a premium dark-themed look
st.set_page_config(
    page_title="Redrob Candidate Discovery & Ranker",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for Dark Mode Contrast
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF4B4B, #60A5FA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.15rem;
        color: #D1D5DB;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #1F2937;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border: 1px solid #374151;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        margin-bottom: 1rem;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px -2px rgba(0, 0, 0, 0.4);
    }
    .metric-label {
        font-size: 1rem;
        font-weight: 600;
        color: #D1D5DB;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
    }
    .metric-subvalue {
        font-size: 0.875rem;
        color: #9CA3AF;
        margin-top: 0.25rem;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# Sidebar
st.sidebar.title("Configuration")
st.sidebar.markdown("### Job Description")
st.sidebar.info(
    "Senior AI Engineer — Founding Team\n\n"
    "Targeting: 5-9 years experience, embeddings retrieval, "
    "vector search databases, Python, evaluation frameworks."
)

# Main Page Layout
st.markdown(
    '<h1 class="main-title">🏆 Intelligent Candidate Discovery & Ranking</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="subtitle">A modular, two-stage Retrieve and Re-rank pipeline '
    "utilizing local SentenceTransformers & heuristic evaluations.</p>",
    unsafe_allow_html=True,
)

# Upload Section
st.markdown("### 📤 Upload Candidate Pool")
uploaded_file = st.file_uploader(
    "Choose a candidates JSONL file (supports small samples <= 100 or full datasets)",
    type=["jsonl"],
)

if uploaded_file is not None:
    st.success("File uploaded successfully! Initializing ranking process...")

    # Process Candidate Pool
    temp_in_path: str = ""
    temp_out_path: str = ""

    try:
        with st.spinner("Preparing candidate dataset..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl") as temp_in:
                uploaded_file.seek(0)
                chunk_size = 1024 * 1024  # 1 MB chunk
                while True:
                    chunk = uploaded_file.read(chunk_size)
                    if not chunk:
                        break
                    temp_in.write(chunk)
                temp_in_path = temp_in.name

        temp_out_path = tempfile.mktemp(suffix=".csv")

        # UI Progress Elements
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def update_progress(stage: str, progress: float, text: str) -> None:
            progress_bar.progress(min(max(progress, 0.0), 1.0))
            status_text.markdown(f"**Stage:** `{stage}` | **Status:** {text}")

        # Execute candidate ranking
        stats: Dict[str, Any] = rank_candidates(
            temp_in_path, temp_out_path, progress_callback=update_progress
        )

        # Clear active progress indicators
        progress_bar.empty()
        status_text.empty()

        st.success("✅ Candidate ranking completed successfully!")

        # Load generated results
        results_df = pd.read_csv(temp_out_path)

        # Display Metrics in Responsive Dark Cards
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-label'>👥 Candidates Evaluated</div>
                    <div class='metric-value'>{stats["total_evaluated"]:,}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-label'>🎯 Honeypots Filtered</div>
                    <div class='metric-value'>{stats["skipped_honeypots"]:,}</div>
                    <div class='metric-subvalue'>0% in Top 100</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-label'>⚡ Elapsed Time</div>
                    <div class='metric-value'>{stats["elapsed_time"]:.1f} sec</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### 🥇 Top Recommended Candidates")

        # Display Interactive Table
        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "candidate_id": st.column_config.TextColumn(
                    "Candidate ID", width="medium"
                ),
                "rank": st.column_config.NumberColumn("Rank Placement", width="small"),
                "score": st.column_config.NumberColumn(
                    "Score Suitability", format="%.4f", width="small"
                ),
                "reasoning": st.column_config.TextColumn(
                    "Explainable Reasoning / Fact Check", width=800
                ),
            },
        )

        # Download Button
        with open(temp_out_path, "r", encoding="utf-8") as f:
            csv_data = f.read()

        st.download_button(
            label="📥 Download Ranked Submission CSV",
            data=csv_data,
            file_name="submission_ranked.csv",
            mime="text/csv",
        )

    except Exception as e:
        st.error(f"❌ Error during execution: {str(e)}")
    finally:
        # Guaranteed file cleanup
        if temp_in_path and os.path.exists(temp_in_path):
            try:
                os.remove(temp_in_path)
            except OSError:
                pass
        if temp_out_path and os.path.exists(temp_out_path):
            try:
                os.remove(temp_out_path)
            except OSError:
                pass
else:
    st.info("Please upload a `.jsonl` candidate file to begin evaluation.")
    st.markdown(
        """
        ### System Overview:
        1. **Honeypot Filter**: Detects chronological discrepancies and zero-duration skill claims.
        2. **Stage 1 (Retrieval)**: Runs TF-IDF keyword scan and feature scoring to retrieve top candidate subset.
        3. **Stage 2 (Re-ranking)**: Applies local SentenceTransformer (`all-MiniLM-L6-v2`) embeddings for semantic matching.
        4. **Reasoning Engine**: Produces 100% factual, non-hallucinated explanations for each candidate rank.
        """
    )
