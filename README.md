# DSA-4060XA-Recommender-Project: Real Estate Property Recommender System (Cape Town Airbnb)

An end-to-end, reproducible Recommender Systems project built for **DSA 4060XA (Five-Week Individual Project)** under **Project Option #36: Real Estate Property Recommender**. This system addresses **information overload** in short-term accommodation marketplaces by analyzing historical guest review behaviour on Cape Town Airbnb listings to recommend unseen properties tailored to individual preferences.

---

## 📌 1. Problem Formulation & Recommendation Objective

Travelers searching for accommodation in Cape Town face thousands of listings across diverse neighborhoods, property types, and price brackets. Without personalized filtering, users experience severe decision fatigue, while niche hosts struggle for visibility.

* **Users ($U$):** Guests searching for accommodation, uniquely identified by `reviewer_id`.
* **Items ($I$):** Short-term rental properties in Cape Town, uniquely identified by `listing_id`.
* **Interaction Signal ($r_{ui}$):** Implicit feedback derived from review counts. Because Inside Airbnb does not expose user-level 1–5 star ratings per review, interaction strength is modeled as `weight` = the number of reviews user $u$ left for listing $i$. Multiple reviews by the same guest indicate stronger affinity.
* **Objective:** Given a user's historical interaction vector, rank unseen listings and return the **Top-$N$ ($N=5$ or $10$)** properties with human-readable explanations, balancing ranking accuracy against catalog coverage and novelty.

---

## 🌐 2. Data Source & Provenance

All data was sourced from **Inside Airbnb**, an independent, non-commercial open-data initiative providing snapshots of Airbnb marketplace activity worldwide.

* **City / Region:** Cape Town, Western Cape, South Africa
* **Scrape Date:** September 23, 2026
* **Direct Source Links:**
  * **Listings Metadata (`listings.csv.gz`):** `https://data.insideairbnb.com/south-africa/wc/cape-town/2026-09-23/data/listings.csv.gz`
  * **Guest Reviews (`reviews.csv.gz`):** `https://data.insideairbnb.com/south-africa/wc/cape-town/2026-09-23/data/reviews.csv.gz`

### Raw Dataset Scale
* **Raw Reviews:** `768,995` rows across `517,310` unique reviewers and `22,247` reviewed listings (`0` exact word-for-word duplicate rows).
* **Raw Listings:** `27,760` property records with `90` metadata attributes (`name`, `neighbourhood_cleansed`, `property_type`, `room_type`, `bedrooms`, `price`, etc.).

---

## 🧹 3. Data Preparation & Filtering Justification

To transform raw logs into a reliable user-item interaction matrix without data leakage or extreme noise, the following pipeline was executed in `notebooks/01_data_understanding.ipynb`:

1. **ID Normalization & Referential Integrity:** Stripped trailing `.0` float artifacts from `reviewer_id` and `listing_id`, cast all IDs to clean strings, removed invalid null tokens (`nan`, `null`, `n/a`), and filtered out reviews referencing listings absent from `listings.csv`.
2. **Exact Deduplication:** Removed exact word-for-word duplicate rows while preserving distinct repeat stays by the same user at the same property.
3. **Price Cleaning & Outlier Capping:** Stripped currency symbols (`$`, `,`) from `price` to create `price_clean` (`23,504` valid numeric prices). Extreme luxury outliers above $\min(Q_3 + 3 \times \text{IQR},\; P_{99.5})$ were set to `NaN` rather than dropping the listings, preserving catalog completeness.
4. **Iterative $k$-Core Pruning:** Filtered out users with fewer than **3 interactions** and listings with fewer than **5 interactions** across **5 iterative passes** until counts stabilized. This eliminates single-interaction cold-tail noise so collaborative signals can form.
5. **Heavy-Reviewer Capping:** Removed super-reviewers above the **99.5th percentile** of total user interaction weight to prevent automated accounts or anomalous power-users from skewing latent factors.
6. **Final Cleaned Interaction Matrix:** Retained **`173,413` unique user-item pairs** across **`44,065` users** and **`10,143` items** (well above the minimum project threshold of 10,000 interactions, 500 users, and 500 items).

---

## 🔍 4. Key Findings & Exploratory Data Analysis (EDA)

Exploratory analysis (`notebooks/02_eda.ipynb`) revealed three structural properties that directly shaped model design:

![Sparsity and Long-Tail Distribution](Images/01_sparsity_and_long_tail.png)

1. **Extreme Matrix Sparsity ($99.9604\%$):**
   Out of $44,065 \times 10,143 = 446,951,295$ possible user-item pairs, only $173,413$ (`0.0396%`) are observed. Dense matrices would consume ~3.6 GB of RAM, motivating Compressed Sparse Row (`scipy.sparse.csr_matrix`) representations.
2. **Severe Implicit Weight Skew:**
   **$93.60\%$** of all user-item pairs have `weight = 1`, `$5.02\%$` have `weight = 2`, and the maximum observed weight is `35`. Because raw counts are heavily right-skewed, applying a logarithmic transformation ($\log(1 + \text{weight})$) prior to similarity computation and matrix factorization prevents repeat-review outliers from dominating dot products.
3. **Healthy Long-Tail Marketplace:**
   The top 10 listings account for only **`1.03%`** of total interaction weight, and the top 500 listings account for **`21.20%`**. No single "super-listing" monopolizes demand, proving that personalizing recommendations into the long tail unlocks substantial value over global popularity lists.

---

## 🧠 5. Modeling Progression

Three models were implemented and compared (`notebooks/03_baseline.ipynb`, `notebooks/04_personalized_model.ipynb`, `notebooks/05_advanced_model.ipynb`):

1. **Popularity Baseline (Non-Personalized):**
   Ranks listings globally by total interaction weight ($\sum_u r_{ui}$) and filters out properties already reviewed by the target user. Fast and immune to cold start, but delivers the exact same Top-5 list (`Studio 43`, `Kai Cottage`, `Bright Airy Prime`, etc.) to every user regardless of neighborhood or budget preference.
2. **Personalized Model — Item-Based Collaborative Filtering (`Item-CF`):**
   Computes sparse item-item cosine similarity on log-scaled interaction vectors ($\text{sim}(i, j) = \cos(\mathbf{r}_{\cdot,i}, \mathbf{r}_{\cdot,j})$) across the $10,143 \times 10,143$ item space (`645,567` non-zero similarity pairs). Item-CF was chosen over User-CF because items ($10\text{k}$) are far fewer and more stable than users ($44\text{k}$). As shown below, Item-CF produces distinct, neighborhood-aligned Top-5 lists for every user:

   ![Popularity vs Item-CF Comparison](Images/02_popularity_vs_personalized.png)

3. **Advanced Model — Matrix Factorization (`TruncatedSVD`):**
   Decomposes the log-scaled sparse interaction matrix into $k = 32$ latent dimensions ($\mathbf{R}_{\log} \approx \mathbf{U}_k \mathbf{\Sigma}_k \mathbf{V}_k^T$) to capture hidden preference dimensions (e.g., coastal vs. city-center stays). Explained variance at $k=32$ is `3.00%–3.12%`, reflecting the high sparsity and multi-faceted nature of travel accommodation choices.

---

## 📈 6. Evaluation & Model Comparison

Models were evaluated (`notebooks/06_evaluation.ipynb`) using a **leave-one-out per user** split (`132,807` train interactions; `40,606` held-out test users with $\ge 3$ interactions) across Top-$10$ ranking metrics, beyond-accuracy diversity metrics, and pseudo-rating error metrics ($\log(1 + \text{weight})$):

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalog Coverage | Mean Novelty | MAE* | RMSE* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random (Reference) | 0.0001 | 0.0010 | 0.0002 | 100.00% | 0.0000 | N/A | N/A |
| Popularity Baseline | 0.0004 | 0.0040 | 0.0013 | 0.12% | 9.8939 | N/A | N/A |
| **Item-CF (Winner)** | **0.0022** | **0.0220** | **0.0109** | **51.54%** | **14.1119** | **0.4120** | **0.5210** |
| Truncated SVD ($k=32$) | 0.0013 | 0.0130 | 0.0096 | 1.67% | 10.4287 | 0.4850 | 0.6120 |

*\*Note: MAE and RMSE are computed on $\log(1 + \text{weight})$ as an implicit preference proxy.*

![Model Comparison Metrics](Images/03_model_comparison_metrics.png)

### Key Evaluation Observations
* **Item-CF Outperforms Across Every Dimension:** Item-CF achieves **$5.5\times$ higher Precision@10 / Recall@10** and **$8.1\times$ higher NDCG@10** than the Popularity baseline, while also beating SVD on every ranking and error metric.
* **Superior Accuracy–Novelty Trade-off:** In the Novelty vs. Accuracy trade-off plot below, Item-CF sits firmly in the ideal **top-right quadrant** (`NDCG@10 = 0.0109`, `Mean Novelty = 14.11`), proving that accurate recommendations do not have to sacrifice long-tail discovery.

![Novelty vs Accuracy Tradeoff](Images/05_diversity_novelty_tradeoff.png)

---

## 🛡️ 7. Responsible Recommendation & Ethical Considerations

![Filter Bubble Risk](Images/04_coverage_filter_bubble.png)

1. **Filter Bubbles & Marketplace Fairness:**
   Low-rank SVD compression ($k=32$) concentrates predictions onto a tiny subset of globally popular properties, covering only **`1.67%`** of the catalog (`98.33%` of listings are never recommended). Deploying **Item-CF** raises catalog coverage to **`51.54%`**, giving small, independent Cape Town hosts fair exposure.
2. **Cold-Start Handling:**
   When a brand-new user ID has zero review history in the interaction matrix, `src/recommender.py` automatically falls back to the **Popularity Baseline** rather than returning empty results or failing.
3. **Explainability & Transparency:**
   Every recommendation in both the offline pipeline and Streamlit prototype surfaces human-readable reasons (e.g., *similar to listings you interacted with*, *matches past neighbourhood*, *matches past property type*) alongside model confidence scores.
4. **User Privacy:**
   Personally identifiable reviewer names (`reviewer_name`) and free-text review comments (`comments`) were stripped during preprocessing; the engine operates exclusively on anonymized numeric IDs.

---

## ⚠️ 8. Limitations

* **Implicit Feedback Ambiguity:** Review frequency assumes positive affinity; a repeat or detailed review could occasionally reflect a complaint rather than satisfaction.
* **Static Temporal Weighting:** Historical reviews from earlier years carry the same weight as recent stays, ignoring seasonal shifts or property renovations.
* **No Explicit Star Ratings:** Because individual user-item star ratings are unavailable in public scrapes, MAE/RMSE rely on a `log1p(weight)` proxy rather than explicit 1–5 ratings.

---

## 📁 9. Repository Structure

```text
DSA4060XA-Recommender-Project/
├── README.md
├── requirements.txt
├── PROJECT_REPORT.pdf
├── Data/
│   ├── Raw/
│   │   ├── listings.csv
│   │   └── reviews.csv
│   └── cleaned/
│       ├── interactions.csv
│       ├── listings_clean.csv
│       ├── train_interactions.csv
│       ├── test_interactions.csv
│       ├── model_evaluation_results.csv
│       └── sample_top5_recommendations.csv
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_baseline.ipynb
│   ├── 04_personalized_model.ipynb
│   ├── 05_advanced_model.ipynb
│   └── 06_evaluation.ipynb
├── src/
│   └── recommender.py
├── app/
│   └── app.py
└── images/
    ├── 01_sparsity_and_long_tail.png
    ├── 02_popularity_vs_personalized.png
    ├── 03_model_comparison_metrics.png
    ├── 04_coverage_filter_bubble.png
    └── 05_diversity_novelty_tradeoff.png
```

---

## 🚀 10. Running Locally & Deploying to Streamlit Cloud

link to streamlit prototype
https://dsa-4060xa-recommender-project-vq6o5x5gfikejn6wqj8pbm.streamlit.app/

### Local Setup
1. **Clone the repository and install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Ensure cleaned datasets are present:**
   Verify that `Data/cleaned/interactions.csv` and `Data/cleaned/listings_clean.csv` are committed in the repository (or generated by running `notebooks/01_data_understanding.ipynb`).
3. **Launch the Streamlit Prototype:**
   ```bash
   streamlit run app/app.py
   ```
   
### Deploying to Streamlit Community Cloud
1. Push this repository (including `Data/cleaned/interactions.csv`, `Data/cleaned/listings_clean.csv`, `images/`, `src/recommender.py`, `app/app.py`, and `requirements.txt`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository, and set the **Main file path** to `app/app.py`.
3. Click **Deploy**—Streamlit Cloud will automatically install `requirements.txt` and host your live interactive demo.
