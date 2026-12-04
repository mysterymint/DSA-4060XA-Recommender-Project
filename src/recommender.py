from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import textwrap
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTERACTIONS_PATH = PROJECT_ROOT / "Data" / "cleaned" / "interactions.csv"
DEFAULT_LISTINGS_CLEAN_PATH = PROJECT_ROOT / "Data" / "cleaned" / "listings_clean.csv"
DEFAULT_LISTINGS_RAW_PATH = PROJECT_ROOT / "Data" / "Raw" / "listings.csv"


def _clean_id(val: Any) -> str:
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s


def _fmt_na(val: Any, prefix: str = "", suffix: str = "", decimals: int | None = None) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
        return "N/A"
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "na", "n/a"}:
        return "N/A"
    if decimals is not None:
        try:
            num = float(val)
            if np.isnan(num) or np.isinf(num):
                return "N/A"
            return f"{prefix}{num:,.{decimals}f}{suffix}"
        except (TypeError, ValueError):
            pass
    return f"{prefix}{s}{suffix}"


def load_interactions(path: Path = DEFAULT_INTERACTIONS_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    user_col = "reviewer_id" if "reviewer_id" in df.columns else "user_id"
    item_col = "listing_id" if "listing_id" in df.columns else "item_id"
    weight_col = "weight" if "weight" in df.columns else None

    out = pd.DataFrame({
        "reviewer_id": df[user_col].map(_clean_id),
        "listing_id": df[item_col].map(_clean_id),
        "weight": pd.to_numeric(df[weight_col], errors="coerce").fillna(1.0) if weight_col else 1.0,
    })
    out = out[(out["reviewer_id"] != "") & (out["listing_id"] != "") & (out["weight"] > 0)]
    return out.groupby(["reviewer_id", "listing_id"], as_index=False)["weight"].sum()


def load_listings_meta(
    cleaned_path: Path = DEFAULT_LISTINGS_CLEAN_PATH,
    raw_path: Path = DEFAULT_LISTINGS_RAW_PATH,
) -> pd.DataFrame:
    if cleaned_path.exists():
        df = pd.read_csv(cleaned_path, low_memory=False)
        if "id" in df.columns and "listing_id" not in df.columns:
            df = df.rename(columns={"id": "listing_id"})
        df["listing_id"] = df["listing_id"].map(_clean_id)
        if "price_clean" not in df.columns:
            if "price" in df.columns:
                df["price_clean"] = (
                    df["price"].astype(str).str.replace(r"[^0-9.]", "", regex=True).replace("", np.nan)
                )
                df["price_clean"] = pd.to_numeric(df["price_clean"], errors="coerce")
            else:
                df["price_clean"] = np.nan
        return df.drop_duplicates("listing_id").set_index("listing_id")

    df = pd.read_csv(raw_path, low_memory=False)
    if "id" in df.columns and "listing_id" not in df.columns:
        df = df.rename(columns={"id": "listing_id"})
    df["listing_id"] = df["listing_id"].map(_clean_id)
    if "price" in df.columns:
        df["price_clean"] = pd.to_numeric(
            df["price"].astype(str).str.replace(r"[^0-9.]", "", regex=True).replace("", np.nan),
            errors="coerce",
        )
    else:
        df["price_clean"] = np.nan
    return df.drop_duplicates("listing_id").set_index("listing_id")


@dataclass
class RecommenderEngine:
    interactions: pd.DataFrame
    listings_meta: pd.DataFrame
    svd_components: int = 24

    def __post_init__(self) -> None:
        self.users = sorted(self.interactions["reviewer_id"].unique())
        self.items = sorted(self.interactions["listing_id"].unique())
        self.user_to_idx = {u: i for i, u in enumerate(self.users)}
        self.item_to_idx = {it: i for i, it in enumerate(self.items)}

        rows = self.interactions["reviewer_id"].map(self.user_to_idx).to_numpy()
        cols = self.interactions["listing_id"].map(self.item_to_idx).to_numpy()
        vals = self.interactions["weight"].to_numpy(dtype=np.float64)

        self.mat = csr_matrix((vals, (rows, cols)), shape=(len(self.users), len(self.items)))
        self.pop_scores = np.asarray(self.mat.sum(axis=0)).ravel()

        # Item-Item Cosine Similarity on log-scaled weights
        log_mat = self.mat.copy()
        log_mat.data = np.log1p(log_mat.data)
        self.item_sim = cosine_similarity(log_mat.T)
        np.fill_diagonal(self.item_sim, 0.0)
        self._log_mat = log_mat

        # TruncatedSVD on log-scaled weights
        n_comp = min(self.svd_components, max(1, min(self.mat.shape) - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.user_factors = self.svd.fit_transform(log_mat)
        self.item_factors = self.svd.components_.T

        self.user_history: dict[str, list[str]] = (
            self.interactions.groupby("reviewer_id")["listing_id"].apply(list).to_dict()
        )
        self.user_seen_set: dict[str, set[str]] = {
            u: set(hist) for u, hist in self.user_history.items()
        }

    def _meta_row(self, listing_id: str) -> dict[str, Any]:
        if listing_id in self.listings_meta.index:
            row = self.listings_meta.loc[listing_id]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            return row.to_dict()
        return {}

    def _explain(self, user_id: str, listing_id: str, model: str) -> str:
        reasons: list[str] = []
        if model == "popularity":
            reasons.append("high overall interaction popularity")
        elif model == "item_cf":
            reasons.append("similar to listings you interacted with (Item-CF)")
        elif model == "svd":
            reasons.append("latent preference match (SVD)")

        cand_meta = self._meta_row(listing_id)
        cand_hood = _fmt_na(cand_meta.get("neighbourhood_cleansed"))
        cand_prop = _fmt_na(cand_meta.get("property_type"))

        past_hoods = set()
        past_props = set()
        for hist_id in self.user_history.get(user_id, []):
            h_meta = self._meta_row(hist_id)
            h_hood = _fmt_na(h_meta.get("neighbourhood_cleansed"))
            h_prop = _fmt_na(h_meta.get("property_type"))
            if h_hood != "N/A":
                past_hoods.add(h_hood)
            if h_prop != "N/A":
                past_props.add(h_prop)

        if cand_hood != "N/A" and cand_hood in past_hoods:
            reasons.append(f"matches past neighbourhood ({cand_hood})")
        if cand_prop != "N/A" and cand_prop in past_props:
            reasons.append(f"matches past property type ({cand_prop})")

        return "; ".join(reasons)

    def recommend(
        self,
        user_id: str,
        top_k: int = 5,
        model: str = "svd",
        exclude_seen: bool = True,
    ) -> list[dict[str, Any]]:
        model_key = model.strip().lower()
        uid = _clean_id(user_id)
        seen = self.user_seen_set.get(uid, set()) if exclude_seen else set()

        if model_key == "popularity":
            scores = self.pop_scores.copy()
        elif model_key == "item_cf":
            if uid in self.user_to_idx:
                u_idx = self.user_to_idx[uid]
                u_vec = self._log_mat[u_idx].toarray().ravel()
                scores = u_vec @ self.item_sim
            else:
                scores = self.pop_scores.copy()
        elif model_key == "svd":
            if uid in self.user_to_idx:
                u_idx = self.user_to_idx[uid]
                scores = self.user_factors[u_idx] @ self.item_factors.T
            else:
                scores = self.pop_scores.copy()
        else:
            raise ValueError(f"Unsupported model '{model}'. Choose from: popularity, item_cf, svd.")

        ranked_indices = np.argsort(-scores)
        results: list[dict[str, Any]] = []

        for idx in ranked_indices:
            item_id = self.items[idx]
            if item_id in seen:
                continue
            meta = self._meta_row(item_id)
            results.append({
                "user_id": uid,
                "rank": len(results) + 1,
                "listing_id": item_id,
                "name": _fmt_na(meta.get("name")),
                "neighbourhood": _fmt_na(meta.get("neighbourhood_cleansed")),
                "property_type": _fmt_na(meta.get("property_type")),
                "bedrooms": _fmt_na(meta.get("bedrooms"), decimals=1),
                "price": _fmt_na(meta.get("price_clean"), decimals=2),
                "score": round(float(scores[idx]), 4),
                "explanation": self._explain(uid, item_id, model_key),
            })
            if len(results) >= top_k:
                break

        return results


def build_engine(
    interactions_path: Path = DEFAULT_INTERACTIONS_PATH,
    listings_clean_path: Path = DEFAULT_LISTINGS_CLEAN_PATH,
    listings_raw_path: Path = DEFAULT_LISTINGS_RAW_PATH,
) -> RecommenderEngine:
    interactions = load_interactions(interactions_path)
    listings_meta = load_listings_meta(listings_clean_path, listings_raw_path)
    return RecommenderEngine(interactions=interactions, listings_meta=listings_meta)


def format_recommendation_cards(recs: list[dict[str, Any]], width: int = 78) -> str:
    if not recs:
        return "No recommendations available."
    inner = max(40, width - 4)
    lines: list[str] = []

    for rec in recs:
        lines.append("+" + "-" * (width - 2) + "+")
        header = f"#{rec['rank']} | Listing {rec['listing_id']} | Score: {rec['score']}"
        for wrapped in textwrap.wrap(header, inner) or [""]:
            lines.append(f"| {wrapped.ljust(inner)} |")
        lines.append("+" + "-" * (width - 2) + "+")

        fields = [
            f"Name         : {rec['name']}",
            f"Neighbourhood: {rec['neighbourhood']} | Type: {rec['property_type']}",
            f"Bedrooms     : {rec['bedrooms']} | Price: {rec['price']}",
            f"Why          : {rec['explanation']}",
        ]
        for f in fields:
            for wrapped in textwrap.wrap(f, inner, subsequent_indent="               ") or [""]:
                lines.append(f"| {wrapped.ljust(inner)} |")
        lines.append("+" + "-" * (width - 2) + "+")
        lines.append("")

    return "\n".join(lines).rstrip()


def format_eval_table(eval_df: pd.DataFrame) -> str:
    if eval_df.empty:
        return "No evaluation metrics found."
    display_df = eval_df.copy()
    for col in display_df.columns:
        if pd.api.types.is_numeric_dtype(display_df[col]):
            display_df[col] = display_df[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")

    cols = list(display_df.columns)
    widths = {c: max(len(str(c)), int(display_df[c].astype(str).map(len).max())) for c in cols}

    sep = "+" + "+".join("-" * (widths[c] + 2) for c in cols) + "+"
    hdr = "|" + "|".join(f" {str(c).ljust(widths[c])} " for c in cols) + "|"
    body = [
        "|" + "|".join(f" {str(row[c]).ljust(widths[c])} " for c in cols) + "|"
        for _, row in display_df.iterrows()
    ]
    return "\n".join([sep, hdr, sep, *body, sep])


if __name__ == "__main__":
    engine = build_engine()
    sample_user = engine.users[0] if engine.users else "100006836"
    print(format_recommendation_cards(engine.recommend(sample_user, top_k=5, model="svd")))

    eval_path = PROJECT_ROOT / "Data" / "cleaned" / "model_evaluation_results.csv"
    if eval_path.exists():
        print("\n" + format_eval_table(pd.read_csv(eval_path)))