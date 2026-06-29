import streamlit as st
import pandas as pd
import json
import tempfile
import os
from rank import rank_candidates

# Set page configuration with a premium dark-themed look
st.set_page_config(
    page_title="Redrob Candidate Discovery & Ranker",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF4B4B, #1A73E8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #5F6368;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F8F9FA;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #E8EAED;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
""",
    unsafe_allow_html=True,
)

# Sidebar
st.sidebar.title("Configuration")
st.sidebar.markdown("### Job Description")
st.sidebar.info(
    "Senior AI Engineer — Founding Team\n\nTargeting: 5-9 years experience, embeddings retrieval, vector search databases, Python, evaluation frameworks."
)

# Main Page Layout
st.markdown(
    '<h1 class="main-title">🏆 Intelligent Candidate Discovery & Ranking</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="subtitle">A modular, two-stage Retrieve and Re-rank pipeline utilizing local SentenceTransformers & heuristic evaluations.</p>',
    unsafe_allow_html=True,
)

# Upload Section
st.markdown("### 📤 Upload Candidate Pool")
uploaded_file = st.file_uploader(
    "Choose a candidates JSONL file (supports small samples <= 100 or full datasets)",
    type=["jsonl"],
)

if uploaded_file is not None:
    st.success("File uploaded successfully!")

    # Process Candidate Pool
    # Save uploaded file to a temporary file in chunks
    with st.spinner("Saving uploaded file to disk..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl") as temp_in:
            uploaded_file.seek(0)
            chunk_size = 1024 * 1024  # 1 MB chunk
            while True:
                chunk = uploaded_file.read(chunk_size)
                if not chunk:
                    break
                temp_in.write(chunk)
            temp_in_path = temp_in.name

    # Define output path
    temp_out_path = tempfile.mktemp(suffix=".csv")

    # Create progress elements in the UI
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def update_progress(stage, progress, text):
        progress_bar.progress(progress)
        status_text.markdown(f"**Stage:** {stage} | **Status:** {text}")

    try:
        # Run ranking script with callback
        stats = rank_candidates(
            temp_in_path, temp_out_path, progress_callback=update_progress
        )

        # Clear progress elements
        progress_bar.empty()
        status_text.empty()

        # Load results
        results_df = pd.read_csv(temp_out_path)

        # Display Statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(
                f"<div class='metric-card'><h4>👥 Candidates Evaluated</h4><h2>{stats['total_evaluated']:,}</h2></div>",
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f"<div class='metric-card'><h4>🎯 Honeypots Filtered</h4><h2>{stats['skipped_honeypots']:,} (0% in Top 100)</h2></div>",
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                f"<div class='metric-card'><h4>⚡ Elapsed Time</h4><h2>{stats['elapsed_time']:.1f} seconds</h2></div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### 🥇 Top Recommended Candidates")

        # Display Interactive Data Table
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

        # Cleanup temp files
        os.remove(temp_in_path)
        os.remove(temp_out_path)

    except Exception as e:
        st.error(f"Error processing files: {e}")
        if os.path.exists(temp_in_path):
            os.remove(temp_in_path)
        if os.path.exists(temp_out_path):
            os.remove(temp_out_path)
else:
    # Instructions if no file uploaded
    st.info(
        "Please upload a `.jsonl` file to begin the candidate discovery and ranking process."
    )
    st.markdown("""
        ### How it works:
        1. **Honeypot Filter**: Cleans profiles, filtering out chronological date issues and zero-duration expert tricks.
        2. **Stage 1 (Retrieval)**: Runs TF-IDF keyword scan and weights profile features to select top candidates.
        3. **Stage 2 (Re-ranking)**: Uses SentenceTransformers (`all-MiniLM-L6-v2`) locally to compute dense vector contextual match.
        4. **Reasoner**: Outputs fact-checked, dynamic, explainable justifications.
    """)
