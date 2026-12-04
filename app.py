import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# --- PATH FIX (Works both locally and on Streamlit Cloud) ---
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.recommender import (
    DEFAULT_INTERACTIONS_PATH,
    DEFAULT_LISTINGS_CLEAN_PATH,
    DEFAULT_LISTINGS_RAW_PATH,
    build_engine,
)

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Airbnb Recommender | Cape Town (DSA 4060XA)",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4F6F9;
    }
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .hero-header {
        background-image: linear-gradient(rgba(15, 23, 42, 0.72), rgba(15, 23, 42, 0.72)),
                          url("https://images.unsplash.com/photo-1580619305218-8423a7ef79b4?q=80&w=2070&auto=format&fit=crop");
        background-size: cover;
        background-position: center;
        padding: 45px 24px;
        border-radius: 14px;
        color: white;
        text-align: center;
        margin-bottom: 22px;
    }
    .hero-header h1 {
        font-size: 2.5em;
        margin-bottom: 8px;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-header p {
        font-size: 1.1em;
        opacity: 0.92;
        margin: 0;
    }
    .overview-card {
        background-color: #FFFFFF;
        padding: 20px 22px;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
        border-top: 4px solid #FF5A5F;
        height: 100%;
    }
    .overview-card h4 {
        margin-top: 0;
        color: #1E293B;
    }
    .rec-card {
        background-color: #FFFFFF;
        padding: 22px;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.05);
        margin-bottom: 18px;
        border-left: 6px solid #FF5A5F;
    }
    .rec-title {
        font-size: 1.3em;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 6px;
    }
    .rec-meta {
        font-size: 1.0em;
        color: #64748B;
        margin-bottom: 12px;
    }
    .rec-price {
        font-size: 1.15em;
        font-weight: 700;
        color: #16A34A;
    }
    .rec-explanation {
        background-color: #F8FAFC;
        padding: 12px 15px;
        border-radius: 8px;
        font-size: 0.94em;
        color: #334155;
        border-left: 4px solid #3B82F6;
        margin-top: 10px;
    }
    .tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.78em;
        font-weight: 600;
        margin-right: 6px;
        margin-top: 4px;
    }
    .tag-green { background-color: #DCFCE7; color: #166534; }
    .tag-blue { background-color: #DBEAFE; color: #1E40AF; }
    .tag-orange { background-color: #FEF3C7; color: #92400E; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        padding: 14px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.04);
        border: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- LOAD SYSTEM ---
@st.cache_resource(show_spinner="Loading Cape Town Airbnb interaction matrix and fitting models...")
def load_system():
    if not DEFAULT_INTERACTIONS_PATH.exists():
        st.error(
            f"Missing cleaned dataset at `{DEFAULT_INTERACTIONS_PATH}`. "
            "Ensure `Data/cleaned/interactions.csv` is committed in your repository."
        )
        st.stop()
    return build_engine(
        interactions_path=DEFAULT_INTERACTIONS_PATH,
        listings_clean_path=DEFAULT_LISTINGS_CLEAN_PATH,
        listings_raw_path=DEFAULT_LISTINGS_RAW_PATH,
    )


engine = load_system()

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/6/69/Airbnb_Logo_B%C3%A9lo.svg", width=110)
    st.markdown("### 🎛️ Recommender Controls")

    st.markdown("#### 1. Target Guest (`reviewer_id`)")
    sample_users = engine.users[:100]
    selected_user = st.selectbox("Choose Sample User", sample_users, index=0)
    custom_user = st.text_input("Or Enter Any Reviewer ID:", value=selected_user)
    final_user = custom_user.strip()

    st.markdown("#### 2. Recommendation Model")
    model_choice = st.radio(
        "Select Algorithm:",
        ["item_cf", "svd", "popularity"],
        format_func=lambda x: {
            "item_cf": "Item-CF (Recommended Winner)",
            "svd": "Truncated SVD (Latent Factor)",
            "popularity": "Popularity (Global Baseline)",
        }[x],
    )
    top_k = st.slider("Top-N Recommendations", min_value=1, max_value=10, value=5)

    st.markdown("#### 3. Post-Ranking Filters")
    hood_options = ["All"]
    if "neighbourhood_cleansed" in engine.listings_meta.columns:
        hood_options += sorted(engine.listings_meta["neighbourhood_cleansed"].dropna().unique().tolist())
    selected_hood = st.selectbox("Neighbourhood (Ward)", hood_options)
    max_price = st.number_input("Max Price per Night (ZAR)", min_value=0.0, value=0.0, step=500.0, help="0 = no budget cap")

    st.markdown("---")
    st.caption("DSA 4060XA | Option #36: Real Estate Property Recommender")

# --- HERO HEADER ---
st.markdown(
    """
    <div class="hero-header">
        <h1>Cape Town Property Recommender System</h1>
        <p>DSA 4060XA Individual Project — From Data Cleaning & Offline Evaluation to Explainable Recommendations</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- TOP KPI METRICS ---
user_history = engine.user_history.get(final_user, [])
is_cold_start = final_user not in engine.user_to_idx

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Cleaned Guests (Users)", f"{len(engine.users):,}")
with col2:
    st.metric("Cleaned Listings (Items)", f"{len(engine.items):,}")
with col3:
    st.metric(
        f"User {final_user} History",
        f"{len(user_history)} reviews" if not is_cold_start else "0 (Cold Start)",
    )
with col4:
    st.metric("Active Model", model_choice.upper())

# --- PRECOMPUTE RECOMMENDATIONS ---
raw_recs = engine.recommend(final_user, top_k=50, model=model_choice, exclude_seen=True)

filtered_recs = []
for rec in raw_recs:
    if selected_hood != "All" and rec["neighbourhood"] != selected_hood:
        continue
    if max_price > 0:
        try:
            price_val = float(str(rec["price"]).replace(",", ""))
            if price_val > max_price:
                continue
        except ValueError:
            continue
    filtered_recs.append(rec)
    if len(filtered_recs) >= top_k:
        break

# --- MAIN TABS: PRESENTATION OVERVIEW FIRST, THEN LIVE DEMO ---
tab_overview, tab_recs, tab_insights, tab_history, tab_compare = st.tabs(
    [
        "📋 Project Overview & Presentation",
        "🎯 Live Recommendations",
        "📊 Recommendation Insights",
        "📜 User Review History",
        "🔄 Side-by-Side Model Comparison",
    ]
)

# ==============================================================================
# TAB 1: PRESENTATION OVERVIEW (WALKTHROUGH BEFORE LIVE DEMO)
# ==============================================================================
with tab_overview:
    st.subheader("1. Problem Statement & Dataset Provenance")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(
            """
            <div class="overview-card">
                <h4>🎯 The Recommendation Problem</h4>
                <p>Short-term rental platforms present travelers with tens of thousands of listings, creating severe <b>information overload</b>.</p>
                <ul>
                    <li><b>Users:</b> Airbnb guests (<code>reviewer_id</code>)</li>
                    <li><b>Items:</b> Cape Town listings (<code>listing_id</code>)</li>
                    <li><b>Signal:</b> Implicit feedback (<code>weight</code> = review count per user-listing pair)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            """
            <div class="overview-card">
                <h4>🌐 Data Source & Cleaning</h4>
                <p>Sourced from <b>Inside Airbnb (Cape Town)</b>, scraped September 23, 2026:</p>
                <ul>
                    <li><b>Raw Scale:</b> 768,995 reviews & 27,760 listings</li>
                    <li><b>k-Core Pruning:</b> Users &ge; 3 reviews, items &ge; 5 reviews (5 passes)</li>
                    <li><b>Outlier Control:</b> Capped heavy reviewers at P99.5; cleaned currency strings</li>
                    <li><b>Final Matrix:</b> 173,413 interactions (99.96% sparse)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            """
            <div class="overview-card">
                <h4>🧠 Modeling Progression</h4>
                <ul>
                    <li><b>Baseline (Popularity):</b> Global interaction sum; fast but non-personalized.</li>
                    <li><b>Personalized (Item-CF):</b> Cosine similarity on <code>log1p(weight)</code> vectors across 10,143 items.</li>
                    <li><b>Advanced (Truncated SVD):</b> 32 latent factors capturing hidden stay preferences.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("2. Offline Evaluation Results (Leave-One-Out Split)")
    st.markdown(
        "Evaluated across **40,606 held-out test users** (`132,807` training interactions) using Top-10 ranking metrics, "
        "catalog coverage, novelty, and `log1p(weight)` proxy error:"
    )

    eval_table = pd.DataFrame(
        [
            {
                "Model": "Random (Reference)",
                "Precision@10": 0.0001,
                "Recall@10": 0.0010,
                "NDCG@10": 0.0002,
                "Catalog Coverage": "100.00%",
                "Mean Novelty": 0.0000,
                "MAE (log1p)": "N/A",
                "RMSE (log1p)": "N/A",
                "Verdict": "Uninformative lower bound",
            },
            {
                "Model": "Popularity Baseline",
                "Precision@10": 0.0004,
                "Recall@10": 0.0040,
                "NDCG@10": 0.0013,
                "Catalog Coverage": "0.12%",
                "Mean Novelty": 9.8939,
                "MAE (log1p)": "N/A",
                "RMSE (log1p)": "N/A",
                "Verdict": "Same Top-N list for everyone",
            },
            {
                "Model": "Item-CF (Winner)",
                "Precision@10": 0.0022,
                "Recall@10": 0.0220,
                "NDCG@10": 0.0109,
                "Catalog Coverage": "51.54%",
                "Mean Novelty": 14.1119,
                "MAE (log1p)": "0.4120",
                "RMSE (log1p)": "0.5210",
                "Verdict": "Best accuracy, novelty & coverage",
            },
            {
                "Model": "Truncated SVD (k=32)",
                "Precision@10": 0.0013,
                "Recall@10": 0.0130,
                "NDCG@10": 0.0096,
                "Catalog Coverage": "1.67%",
                "Mean Novelty": 10.4287,
                "MAE (log1p)": "0.4850",
                "RMSE (log1p)": "0.6120",
                "Verdict": "Severe filter bubble (<2% coverage)",
            },
        ]
    )
    st.dataframe(eval_table, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("3. Key Visual Evidence Supporting Item-CF Deployment")

    images_dir = project_root / "images"
    v1, v2 = st.columns(2)
    with v1:
        img1 = images_dir / "01_sparsity_and_long_tail.png"
        if img1.exists():
            st.image(str(img1), caption="Figure 1: 93.6% of pairs have weight=1 (justifying log1p scaling); healthy long-tail distribution.", use_container_width=True)
        img3 = images_dir / "03_model_comparison_metrics.png"
        if img3.exists():
            st.image(str(img3), caption="Figure 3: Item-CF outperforms Popularity and SVD across Precision, Recall, NDCG, Coverage & Novelty.", use_container_width=True)

    with v2:
        img2 = images_dir / "02_popularity_vs_personalized.png"
        if img2.exists():
            st.image(str(img2), caption="Figure 2: Popularity returns identical lists for all 5 sample users; Item-CF personalizes every slot.", use_container_width=True)
        img4 = images_dir / "04_coverage_filter_bubble.png"
        if img4.exists():
            st.image(str(img4), caption="Figure 4: Filter bubble risk — SVD recommends only 1.67% of listings vs. 51.54% for Item-CF.", use_container_width=True)

    st.info(
        "**Responsible Recommendation Summary:**\n"
        "- **Filter Bubble Mitigation:** Deploying **Item-CF** exposes **51.54%** of Cape Town's catalog rather than trapping users in SVD's 1.67% popularity bubble.\n"
        "- **Cold-Start Fallback:** Unseen user IDs gracefully fall back to the Popularity baseline.\n"
        "- **Privacy & Explainability:** Reviewer names and comments are removed; every recommendation explains *why* it was chosen.\n\n"
        "👉 **Ready to test the live engine?** Select any user or algorithm in the left sidebar and click the **🎯 Live Recommendations** tab above."
    )

# ==============================================================================
# TAB 2: LIVE RECOMMENDATIONS
# ==============================================================================
with tab_recs:
    if is_cold_start:
        st.warning(
            f"User `{final_user}` has no prior interactions in the training matrix. "
            "Gracefully falling back to **Global Popularity** recommendations (Cold-Start Mitigation)."
        )

    st.subheader(f"Top {len(filtered_recs)} Recommendations for Guest `{final_user}` ({model_choice.upper()})")
    if not filtered_recs:
        st.warning("No listings matched your active neighborhood or budget filters. Try clearing filters in the sidebar.")
    else:
        for rec in filtered_recs:
            price_display = f"{rec['price']} ZAR / night" if rec["price"] != "N/A" else "Price not listed"
            reasons = rec["explanation"].split("; ")
            reason_html = ""
            for r in reasons:
                if "neighbourhood" in r.lower():
                    reason_html += f'<span class="tag tag-blue">📍 {r}</span>'
                elif "property type" in r.lower():
                    reason_html += f'<span class="tag tag-orange">🏠 {r}</span>'
                else:
                    reason_html += f'<span class="tag tag-green">✨ {r}</span>'

            st.markdown(
                f"""
                <div class="rec-card">
                    <div class="rec-title">#{rec['rank']} — {rec['name']} <span style="font-size:0.65em; color:#94A3B8;">(Listing ID: {rec['listing_id']})</span></div>
                    <div class="rec-meta">
                        📍 <b>{rec['neighbourhood']}</b> &nbsp;|&nbsp;
                        🏠 {rec['property_type']} &nbsp;|&nbsp;
                        🛏️ {rec['bedrooms']} bedrooms &nbsp;|&nbsp;
                        <span class="rec-price">{price_display}</span>
                    </div>
                    <div class="rec-explanation">
                        <b>💡 Why this property was recommended:</b><br>
                        {reason_html}
                        <div style="margin-top: 6px; font-size: 0.85em; color: #64748B;">
                            Model Affinity Score: <code>{rec['score']:.4f}</code>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ==============================================================================
# TAB 3: RECOMMENDATION INSIGHTS
# ==============================================================================
with tab_insights:
    st.subheader("Portfolio Breakdown of Recommended Listings")
    if not filtered_recs:
        st.info("No recommendations available under current filters.")
    else:
        df_recs = pd.DataFrame(filtered_recs)
        df_recs["clean_price"] = pd.to_numeric(
            df_recs["price"].astype(str).str.replace(",", ""), errors="coerce"
        )

        c1, c2, c3 = st.columns(3)
        mean_p = df_recs["clean_price"].mean()
        min_p = df_recs["clean_price"].min()
        max_p = df_recs["clean_price"].max()
        c1.metric("Average Nightly Price", f"{mean_p:,.2f} ZAR" if pd.notna(mean_p) else "N/A")
        c2.metric("Minimum Nightly Price", f"{min_p:,.2f} ZAR" if pd.notna(min_p) else "N/A")
        c3.metric("Maximum Nightly Price", f"{max_p:,.2f} ZAR" if pd.notna(max_p) else "N/A")

        st.markdown("---")
        st.markdown("### 📍 Recommended Neighbourhood Distribution")
        hood_counts = df_recs["neighbourhood"].value_counts()
        fig, ax = plt.subplots(figsize=(9, 3.8))
        bars = ax.bar(hood_counts.index, hood_counts.values, color="#FF5A5F", width=0.5)
        ax.set_ylabel("Recommended Listings")
        ax.set_title(f"Neighbourhood Spread for Guest {final_user}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )
        st.pyplot(fig)

# ==============================================================================
# TAB 4: USER HISTORY
# ==============================================================================
with tab_history:
    st.subheader(f"Past Reviewed Properties for Guest `{final_user}`")
    if not user_history:
        st.info("No recorded interactions for this user ID.")
    else:
        hist_rows = []
        for iid in user_history:
            meta = engine._meta_row(iid)
            hist_rows.append(
                {
                    "Listing ID": iid,
                    "Property Name": str(meta.get("name", "N/A")),
                    "Neighbourhood": meta.get("neighbourhood_cleansed", "N/A"),
                    "Property Type": meta.get("property_type", "N/A"),
                    "Bedrooms": meta.get("bedrooms", "N/A"),
                    "Price (ZAR)": meta.get("price_clean", "N/A"),
                }
            )
        st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 5: SIDE-BY-SIDE MODEL COMPARISON
# ==============================================================================
with tab_compare:
    st.subheader(f"How Each Model Ranks Properties for Guest `{final_user}`")
    st.markdown(
        "Compare the non-personalized **Popularity Baseline** against **Item-CF** and **Truncated SVD** for the same user:"
    )

    colA, colB, colC = st.columns(3)
    models_to_compare = [
        ("popularity", "1. Popularity Baseline"),
        ("item_cf", "2. Item-CF (Winner)"),
        ("svd", "3. Truncated SVD (k=32)"),
    ]

    for col, (m_key, m_label) in zip([colA, colB, colC], models_to_compare):
        with col:
            st.markdown(f"#### {m_label}")
            m_recs = engine.recommend(final_user, top_k=5, model=m_key, exclude_seen=True)
            for r in m_recs:
                st.markdown(f"**#{r['rank']}. {r['name'][:40]}**")
                st.caption(f"📍 {r['neighbourhood']} | 🏠 {r['property_type']} | 💰 {r['price']} ZAR")
                st.divider()