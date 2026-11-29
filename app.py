from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics import pairwise_distances_argmin
from sklearn.decomposition import PCA
from sklearn.model_selection import ParameterGrid

try:
    from kmodes.kprototypes import KPrototypes
    KPROTOTYPES_AVAILABLE = True
except Exception:
    KPROTOTYPES_AVAILABLE = False

st.set_page_config(page_title="Hotel Intelligence System", page_icon="🏨", layout="wide")

BOOKING_FEATURES = {
    "Booking Time": "lead_time",
    "Arrival Month": "arrival_date_month",
    "Hotel Type": "hotel",
    "Weekend Nights": "stays_in_weekend_nights",
    "Weekday Nights": "stays_in_week_nights",
    "Adults": "adults",
    "Children": "children",
    "Babies": "babies",
    "Booking Channel": "market_segment",
    "Reserved Room Type": "reserved_room_type",
    "Price (ADR)": "adr",
    "Booking Changes": "booking_changes",
    "Special Requests": "total_of_special_requests",
}
GUEST_FEATURES = {
    "Repeated Guest": "is_repeated_guest",
    "Previous Bookings Not Cancelled": "previous_bookings_not_canceled",
    "Previous Cancellations": "previous_cancellations",
    "Guest Type": "customer_type",
    "Country": "country",
    "Spending (ADR)": "adr",
    "Meal Preference": "meal",
    "Room Preference": "reserved_room_type",
    "Special Requests": "total_of_special_requests",
    "Weekday Stay Nights": "stays_in_week_nights",
    "Adults": "adults",
    "Children": "children",
    "Babies": "babies",
}

NUMERIC_DEFAULTS = {
    "missing_numeric": "Median",
    "missing_categorical": "Mode",
    "outlier_method": "Keep",
    "scaler": "StandardScaler",
}


def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv("hotel_bookings.csv")


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    for col in ["adults", "children", "babies"]:
        if col in x:
            x[col] = pd.to_numeric(x[col], errors="coerce").fillna(0)
    x["total_guests"] = x[[c for c in ["adults", "children", "babies"] if c in x]].sum(axis=1)
    x["total_stay_nights"] = x.get("stays_in_weekend_nights", 0) + x.get("stays_in_week_nights", 0)
    x["has_children"] = ((x.get("children", 0) + x.get("babies", 0)) > 0).astype(int)
    x["booking_value_estimate"] = x.get("adr", 0).fillna(0) * x["total_stay_nights"]
    denom = x["total_stay_nights"].replace(0, np.nan)
    x["weekend_stay_ratio"] = (x.get("stays_in_weekend_nights", 0) / denom).fillna(0)
    x["weekday_stay_ratio"] = (x.get("stays_in_week_nights", 0) / denom).fillna(0)
    if "agent" in x:
        x["has_agent"] = x["agent"].notna().astype(int)
    if "company" in x:
        x["has_company"] = x["company"].notna().astype(int)
    if "arrival_date_month" in x:
        month_map = {m: i for i, m in enumerate(
            ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], 1)}
        month_num = x["arrival_date_month"].map(month_map)
        x["arrival_month_num"] = month_num
        x["arrival_month_sin"] = np.sin(2 * np.pi * month_num / 12)
        x["arrival_month_cos"] = np.cos(2 * np.pi * month_num / 12)
        x["arrival_season"] = month_num.map(lambda m: "Unknown" if pd.isna(m) else ("Winter" if m in [12, 1, 2] else "Spring" if m in [3, 4, 5] else "Summer" if m in [6, 7, 8] else "Autumn"))
    if "lead_time" in x:
        x["lead_time_category"] = pd.cut(x["lead_time"], bins=[-1, 7, 30, 90, np.inf], labels=["Short", "Medium", "Long", "Very Long"]).astype(str)
    # Historical cancellation rate: only a descriptive proxy, not a booking-time feature.
    if {"previous_cancellations", "previous_bookings_not_canceled"}.issubset(x.columns):
        total_prev = x["previous_cancellations"].fillna(0) + x["previous_bookings_not_canceled"].fillna(0)
        x["historical_cancellation_rate"] = (x["previous_cancellations"].fillna(0) / total_prev.replace(0, np.nan)).fillna(0)
    return x


def preprocess_data(raw: pd.DataFrame, numeric_method: str, categorical_method: str,
                    duplicate_action: str, outlier_method: str, outlier_cols: list[str],
                    remove_invalid_adr: bool) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    report = {"rows_before": len(df), "duplicates_found": int(df.duplicated().sum())}
    if duplicate_action == "Remove exact duplicates":
        df = df.drop_duplicates().copy()
    if "children" in df:
        df["children"] = pd.to_numeric(df["children"], errors="coerce").fillna(0)
    if "country" in df:
        df["country"] = df["country"].fillna("Unknown")
    for c in ["agent", "company"]:
        if c in df:
            # Preserve missingness as business meaning; do not invent an ID.
            df[c] = df[c].astype("object").where(df[c].notna(), "Unknown")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    for c in num_cols:
        if df[c].isna().any():
            if numeric_method == "Drop rows with missing numeric values":
                df = df.dropna(subset=[c])
            else:
                value = df[c].mean() if numeric_method == "Mean" else df[c].median()
                df[c] = df[c].fillna(value)
    for c in cat_cols:
        if df[c].isna().any():
            if categorical_method == "Drop rows with missing categorical values":
                df = df.dropna(subset=[c])
            else:
                mode = df[c].mode(dropna=True)
                fill = mode.iloc[0] if len(mode) else "Unknown"
                df[c] = df[c].fillna(fill)
    if remove_invalid_adr and "adr" in df:
        df = df[df["adr"].ge(0)].copy()
    if outlier_method in ["IQR clipping", "Winsorize 1%-99%"]:
        for c in outlier_cols:
            if c not in df or not pd.api.types.is_numeric_dtype(df[c]):
                continue
            if outlier_method == "IQR clipping":
                q1, q3 = df[c].quantile([.25, .75])
                iqr = q3 - q1
                df[c] = df[c].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
            else:
                lo, hi = df[c].quantile([.01, .99])
                df[c] = df[c].clip(lo, hi)
    report["rows_after"] = len(df)
    report["duplicates_after"] = int(df.duplicated().sum())
    report["missing_after"] = int(df.isna().sum().sum())
    return add_engineered_features(df), report


def choose_features(df: pd.DataFrame, segment: str, extra_features: list[str]) -> tuple[list[str], list[str]]:
    base = list(BOOKING_FEATURES.values()) if segment == "Booking" else list(GUEST_FEATURES.values())
    features = [c for c in base + extra_features if c in df.columns]
    # Prevent direct leakage from final booking outcome and post-stay status fields.
    forbidden = {"is_canceled", "reservation_status", "reservation_status_date", "assigned_room_type"}
    features = [c for c in features if c not in forbidden]
    return features, [c for c in features if pd.api.types.is_numeric_dtype(df[c])]


def prepare_matrix(df: pd.DataFrame, features: list[str], max_country_levels: int = 20):
    X = df[features].copy()
    for c in X.select_dtypes(include=np.number):
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in X.select_dtypes(exclude=np.number):
        X[c] = X[c].astype(str).fillna("Unknown")
        if c == "country":
            top = X[c].value_counts().nlargest(max_country_levels).index
            X[c] = X[c].where(X[c].isin(top), "Other")
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", encoder)]), categorical))
    prep = ColumnTransformer(transformers, remainder="drop")
    matrix = prep.fit_transform(X)
    return X, np.asarray(matrix, dtype=np.float32), numeric, categorical


def score_clustering(matrix: np.ndarray, labels: np.ndarray) -> dict:
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return {"silhouette": np.nan, "davies_bouldin": np.nan}
    return {
        "silhouette": float(silhouette_score(matrix, labels, sample_size=min(3000, len(labels)), random_state=42)),
        "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
    }


def run_clustering(df: pd.DataFrame, segment: str, algorithm: str, k: int,
                   random_state: int, sample_limit: int, params: dict) -> tuple[pd.DataFrame, dict, object]:
    features, _ = choose_features(df, segment, [])
    if len(features) < 2:
        raise ValueError("Not enough available features in the dataset for this segmentation.")
    X_raw, matrix, numeric, categorical = prepare_matrix(df, features)
    n = len(df)
    rng = np.random.RandomState(random_state)
    idx = rng.choice(n, size=min(sample_limit, n), replace=False) if n > sample_limit else np.arange(n)
    sample_matrix = matrix[idx]
    k = min(max(2, int(k)), max(2, len(idx) - 1))
    model = None
    if algorithm == "K-Means":
        model = KMeans(n_clusters=k, init=params.get("init", "k-means++"), n_init=int(params.get("n_init", 10)), random_state=random_state)
        model.fit(sample_matrix)
        labels = model.predict(matrix)
    elif algorithm == "GMM":
        model = GaussianMixture(n_components=k, covariance_type=params.get("covariance_type", "diag"), random_state=random_state, reg_covar=1e-5)
        model.fit(sample_matrix)
        labels = model.predict(matrix)
    elif algorithm == "Agglomerative Clustering":
        linkage = params.get("linkage", "ward")
        model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
        sample_labels = model.fit_predict(sample_matrix)
        # Agglomerative has no native predict(); assign new rows to nearest sample-cluster centroid.
        centers = np.vstack([sample_matrix[sample_labels == c].mean(axis=0) for c in sorted(np.unique(sample_labels))])
        labels = pairwise_distances_argmin(matrix, centers)
    elif algorithm == "K-Prototypes":
        if not KPROTOTYPES_AVAILABLE:
            raise ImportError("K-Prototypes requires the 'kmodes' package. Install it with: pip install kmodes")
        # K-Prototypes expects numeric and categorical columns in one object matrix.
        raw = X_raw.copy()
        for c in numeric:
            med = pd.to_numeric(raw[c], errors="coerce").median()
            raw[c] = StandardScaler().fit_transform(pd.to_numeric(raw[c], errors="coerce").fillna(med).to_numpy().reshape(-1, 1)).ravel()
        for c in categorical:
            raw[c] = raw[c].fillna("Unknown").astype(str)
        combined = raw.to_numpy(dtype=object)
        cat_idx = [raw.columns.get_loc(c) for c in categorical]
        model = KPrototypes(n_clusters=k, init="Cao", n_init=int(params.get("n_init", 3)), gamma=float(params.get("gamma", 0.5)), verbose=0, random_state=random_state)
        model.fit(combined[idx], categorical=cat_idx)
        labels = model.predict(combined, categorical=cat_idx)
    else:
        raise ValueError("Unsupported algorithm")
    # Evaluate on the fitted sample for fair and bounded compute.
    sample_labels = np.asarray(labels)[idx]
    metrics = score_clustering(sample_matrix, sample_labels)
    counts = pd.Series(labels).value_counts().sort_index()
    metrics.update({"algorithm": algorithm, "clusters": int(len(counts)), "rows_clustered": int(n),
                    "evaluation_sample": int(len(idx)), "smallest_cluster_pct": float(counts.min() / n * 100)})
    result = df.copy()
    result["cluster"] = labels
    return result, metrics, model


def recommendations(profile: pd.DataFrame, segment: str) -> list[str]:
    recs = []
    avg = profile
    if segment == "Booking":
        lead = avg.get("lead_time", np.nan)
        stay = avg.get("total_stay_nights", np.nan)
        guests = avg.get("total_guests", np.nan)
        adr = avg.get("adr", np.nan)
        if pd.notna(lead) and lead > 90: recs.append("提供 Early-bird Promotion，并尽早开展到店前沟通。")
        elif pd.notna(lead) and lead <= 14: recs.append("测试 Last-minute Deal 与短期入住套餐。")
        if pd.notna(stay) and stay >= 4: recs.append("推广 Long-stay Package，并评估连续入住折扣。")
        if pd.notna(guests) and guests >= 3: recs.append("推广 Family / Group Package，检查家庭房与加床需求。")
        if pd.notna(adr) and adr > 100: recs.append("针对较高 ADR 订单测试 Premium Upgrade 与个性化服务。")
        recs.append("按该 Cluster 的主要 Booking Channel 与 Arrival Month 安排渠道营销和季节性促销。")
    else:
        repeat = avg.get("is_repeated_guest", np.nan)
        adr = avg.get("adr", np.nan)
        prev_cancel = avg.get("previous_cancellations", np.nan)
        if pd.notna(repeat) and repeat >= .5: recs.append("建立 Loyalty Programme，提供回头客权益与个性化优惠。")
        else: recs.append("针对新客设计 Welcome Offer，并在入住后开展回访以促进复购。")
        if pd.notna(adr) and adr > 100: recs.append("测试 VIP Service、房型升级和高价值客群专属权益。")
        if pd.notna(prev_cancel) and prev_cancel > 0: recs.append("观察历史取消行为，优化预订提醒与灵活政策；不要仅凭 Cluster 标签惩罚客人。")
        recs.append("根据该 Cluster 的主要 Country、Meal 和 Room Preference 调整服务与营销内容。")
    return recs


def profile_table(clustered: pd.DataFrame, segment: str) -> pd.DataFrame:
    numeric_cols = [c for c in ["lead_time", "adr", "total_stay_nights", "total_guests", "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled", "total_of_special_requests", "stays_in_week_nights"] if c in clustered]
    rows = []
    for cid, group in clustered.groupby("cluster"):
        row = {"Cluster": int(cid), "Bookings": len(group), "Share (%)": round(len(group) / len(clustered) * 100, 2)}
        for c in numeric_cols:
            row[f"Avg {c}"] = round(float(group[c].mean()), 2)
        for c in ["hotel", "market_segment", "customer_type", "reserved_room_type", "meal", "country"]:
            if c in group:
                row[f"Top {c}"] = str(group[c].mode(dropna=True).iloc[0]) if not group[c].mode(dropna=True).empty else "Unknown"
        rows.append(row)
    return pd.DataFrame(rows)


st.markdown("<style>.block-container{padding-top:1.5rem}.metric-card{border:1px solid #333;border-radius:12px;padding:14px}</style>", unsafe_allow_html=True)
st.title("🏨 Hotel Booking & Guest Intelligence System")
st.caption("Booking behaviour • Guest segmentation • Model optimization • Management insights")

with st.sidebar:
    st.header("System Navigation")
    page = st.radio("Go to", ["Overview", "Data Preprocessing", "Booking Segmentation", "Guest Segmentation", "Model Comparison", "Recommendations & Export"])
    st.divider()
    uploaded = st.file_uploader("Upload hotel_bookings.csv", type=["csv"])

try:
    if "raw_df" not in st.session_state or uploaded is not None:
        st.session_state.raw_df = load_data(uploaded)
except Exception as e:
    st.error(f"Cannot load dataset: {e}")
    st.stop()
raw = st.session_state.raw_df

if "processed_df" not in st.session_state:
    st.session_state.processed_df = add_engineered_features(raw.copy())

if page == "Overview":
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(raw):,}")
    c2.metric("Features", len(raw.columns))
    c3.metric("Duplicate Rows", f"{raw.duplicated().sum():,}")
    c4.metric("Missing Cells", f"{raw.isna().sum().sum():,}")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Hotel Type Distribution")
        if "hotel" in raw:
            st.plotly_chart(px.pie(raw, names="hotel", hole=.5), use_container_width=True)
    with right:
        st.markdown("#### Missing Values (Top 15)")
        miss = raw.isna().sum().sort_values(ascending=False).head(15).reset_index()
        miss.columns = ["Column", "Missing"]
        st.plotly_chart(px.bar(miss, x="Missing", y="Column", orientation="h"), use_container_width=True)
    st.markdown("#### Dataset Preview")
    st.dataframe(raw.head(20), use_container_width=True)

elif page == "Data Preprocessing":
    st.subheader("Manual Data Preprocessing")
    st.info("选择处理方式后点击 Apply。原始数据会保留在内存中，处理结果保存为当前 session 的 processed dataset。")
    a, b = st.columns(2)
    with a:
        duplicate_action = st.selectbox("Duplicate Handling", ["Keep all rows", "Remove exact duplicates"])
        numeric_method = st.selectbox("Numeric Missing Values", ["Median", "Mean", "Drop rows with missing numeric values"])
        categorical_method = st.selectbox("Categorical Missing Values", ["Mode", "Drop rows with missing categorical values"])
    with b:
        outlier_method = st.selectbox("Outlier Handling", ["Keep", "IQR clipping", "Winsorize 1%-99%"])
        outlier_cols = st.multiselect("Outlier Columns", [c for c in raw.select_dtypes(include=np.number).columns if c not in ["is_canceled", "is_repeated_guest"]], default=[c for c in ["lead_time", "adr", "stays_in_week_nights"] if c in raw])
        remove_invalid_adr = st.checkbox("Remove negative ADR records", value=True)
    if st.button("Apply Preprocessing", type="primary"):
        processed, report = preprocess_data(raw, numeric_method, categorical_method, duplicate_action, outlier_method, outlier_cols, remove_invalid_adr)
        st.session_state.processed_df = processed
        st.session_state.preprocessing_report = report
        st.success("Preprocessing completed.")
    if "preprocessing_report" in st.session_state:
        st.json(st.session_state.preprocessing_report)
    processed = st.session_state.processed_df
    st.markdown("#### Processed Data Preview")
    st.caption(f"{len(processed):,} rows × {len(processed.columns)} columns")
    st.dataframe(processed.head(30), use_container_width=True)
    st.download_button("Download Processed CSV", processed.to_csv(index=False).encode("utf-8-sig"), "processed_hotel_bookings.csv", "text/csv")

elif page in ["Booking Segmentation", "Guest Segmentation"]:
    segment = "Booking" if page == "Booking Segmentation" else "Guest"
    st.subheader(f"{segment} Segmentation")
    df = st.session_state.processed_df
    default_map = BOOKING_FEATURES if segment == "Booking" else GUEST_FEATURES
    available_defaults = [v for v in default_map.values() if v in df.columns]
    safe_options = [c for c in df.columns if c not in {"is_canceled", "reservation_status", "reservation_status_date", "assigned_room_type"}]
    selected = st.multiselect("Select Features (manual feature selection)", options=safe_options, default=available_defaults)
    algorithm = st.selectbox("Clustering Algorithm", ["K-Means", "K-Prototypes", "Gaussian Mixture Model", "Agglomerative Clustering"])
    if algorithm == "Gaussian Mixture Model": algorithm = "GMM"
    c1, c2, c3 = st.columns(3)
    with c1: k = st.slider("Number of Clusters", 2, 10, 4)
    with c2: sample_limit = st.select_slider("Training Sample Size", options=[3000, 5000, 8000, 12000, 20000], value=8000)
    with c3: random_state = st.number_input("Random State", min_value=0, max_value=9999, value=42)
    st.markdown("#### Hyperparameter Tuning")
    tuning = st.radio("Tuning Mode", ["Manual", "Automatic Search"], horizontal=True)
    params = {}
    if algorithm == "K-Means":
        params["init"] = st.selectbox("Initialization", ["k-means++", "random"])
        params["n_init"] = st.selectbox("n_init", [10, 20, 30], index=1)
    elif algorithm == "GMM":
        params["covariance_type"] = st.selectbox("Covariance Type", ["diag", "full", "tied", "spherical"], index=0)
    elif algorithm == "Agglomerative Clustering":
        params["linkage"] = st.selectbox("Linkage", ["ward", "complete", "average"], index=0)
    elif algorithm == "K-Prototypes":
        params["gamma"] = st.select_slider("Gamma", options=[0.25, 0.5, 1.0, 2.0, 3.0], value=0.5)
        params["n_init"] = 3
        if not KPROTOTYPES_AVAILABLE:
            st.warning("K-Prototypes is not installed. Run: pip install kmodes")
    if tuning == "Automatic Search":
        st.caption("Automatic Search compares a bounded set of K / model settings using the evaluation sample. It is not exhaustive grid search over every possible configuration.")
    if st.button(f"Run {segment} Clustering", type="primary", disabled=(len(selected) < 2 or (algorithm == "K-Prototypes" and not KPROTOTYPES_AVAILABLE))):
        try:
            work = df.copy()
            # Use user-selected features while preserving the remaining columns for profiles/recommendations.
            base = list(default_map.values())
            features = [c for c in selected if c in work.columns]
            if tuning == "Automatic Search":
                candidate_ks = [2, 3, 4, 5, 6, 7, 8]
                if algorithm == "K-Means": candidates = [{"init": init, "n_init": ni} for init in ["k-means++", "random"] for ni in [10, 20]]
                elif algorithm == "GMM": candidates = [{"covariance_type": cov} for cov in ["diag", "full", "tied", "spherical"]]
                elif algorithm == "Agglomerative Clustering": candidates = [{"linkage": link} for link in ["ward", "complete", "average"]]
                else: candidates = [{"gamma": g, "n_init": 2} for g in [0.25, 0.5, 1.0, 2.0]]
                best = None
                tuning_rows = []
                original_choose = choose_features
                # temporary local runner uses selected feature list through a local feature override
                for kk in candidate_ks:
                    for pp in candidates:
                        try:
                            # Build matrix from selected fields and fit candidate model.
                            Xraw, mat, nums, cats = prepare_matrix(work, features)
                            nrows = len(work); rng = np.random.RandomState(int(random_state))
                            ix = rng.choice(nrows, min(sample_limit, nrows), replace=False) if nrows > sample_limit else np.arange(nrows)
                            sm = mat[ix]
                            if algorithm == "K-Means":
                                m = KMeans(n_clusters=kk, init=pp["init"], n_init=pp["n_init"], random_state=int(random_state)).fit(sm)
                                lab = m.predict(sm)
                            elif algorithm == "GMM":
                                m = GaussianMixture(n_components=kk, covariance_type=pp["covariance_type"], random_state=int(random_state), reg_covar=1e-5).fit(sm)
                                lab = m.predict(sm)
                            elif algorithm == "Agglomerative Clustering":
                                m = AgglomerativeClustering(n_clusters=kk, linkage=pp["linkage"])
                                lab = m.fit_predict(sm)
                            else:
                                raw_mix = Xraw.copy()
                                for cc in nums:
                                    med = pd.to_numeric(raw_mix[cc], errors="coerce").median()
                                    raw_mix[cc] = StandardScaler().fit_transform(pd.to_numeric(raw_mix[cc], errors="coerce").fillna(med).to_numpy().reshape(-1,1)).ravel()
                                for cc in cats: raw_mix[cc] = raw_mix[cc].fillna("Unknown").astype(str)
                                obj = raw_mix.to_numpy(dtype=object); ci = [raw_mix.columns.get_loc(cc) for cc in cats]
                                m = KPrototypes(n_clusters=kk, init="Cao", n_init=2, gamma=pp["gamma"], verbose=0, random_state=int(random_state)).fit(obj[ix], categorical=ci)
                                lab = m.predict(obj[ix], categorical=ci)
                            met = score_clustering(sm, lab)
                            tuning_rows.append({"k": kk, **pp, **met})
                            if np.isfinite(met["silhouette"]) and (best is None or met["silhouette"] > best["silhouette"]):
                                best = {"k": kk, "params": pp, **met}
                        except Exception:
                            continue
                if best is None: raise RuntimeError("No valid tuning configuration produced a score. Try fewer features or another algorithm.")
                k, params = best["k"], best["params"]
                st.session_state[f"{segment.lower()}_tuning"] = pd.DataFrame(tuning_rows).sort_values("silhouette", ascending=False)
                st.success(f"Best configuration: k={k}, params={params}, Silhouette={best['silhouette']:.4f}")
            # Use the exact user-selected feature list in the final fit.
            Xraw, matrix, nums, cats = prepare_matrix(work, features)
            nrows = len(work); rng = np.random.RandomState(int(random_state))
            ix = rng.choice(nrows, min(sample_limit, nrows), replace=False) if nrows > sample_limit else np.arange(nrows)
            sm = matrix[ix]
            kk = int(k)
            if algorithm == "K-Means":
                model = KMeans(n_clusters=kk, init=params.get("init", "k-means++"), n_init=int(params.get("n_init", 20)), random_state=int(random_state)).fit(sm)
                labels = model.predict(matrix)
            elif algorithm == "GMM":
                model = GaussianMixture(n_components=kk, covariance_type=params.get("covariance_type", "diag"), random_state=int(random_state), reg_covar=1e-5).fit(sm)
                labels = model.predict(matrix)
            elif algorithm == "Agglomerative Clustering":
                model = AgglomerativeClustering(n_clusters=kk, linkage=params.get("linkage", "ward"))
                sample_labels = model.fit_predict(sm)
                centers = np.vstack([sm[sample_labels == c].mean(axis=0) for c in sorted(np.unique(sample_labels))])
                labels = pairwise_distances_argmin(matrix, centers)
            else:
                if not KPROTOTYPES_AVAILABLE: raise ImportError("Install kmodes first: pip install kmodes")
                raw_mix = Xraw.copy()
                for cc in nums:
                    med = pd.to_numeric(raw_mix[cc], errors="coerce").median()
                    raw_mix[cc] = StandardScaler().fit_transform(pd.to_numeric(raw_mix[cc], errors="coerce").fillna(med).to_numpy().reshape(-1,1)).ravel()
                for cc in cats: raw_mix[cc] = raw_mix[cc].fillna("Unknown").astype(str)
                obj = raw_mix.to_numpy(dtype=object); ci = [raw_mix.columns.get_loc(cc) for cc in cats]
                model = KPrototypes(n_clusters=kk, init="Cao", n_init=int(params.get("n_init", 3)), gamma=float(params.get("gamma", .5)), verbose=0, random_state=int(random_state)).fit(obj[ix], categorical=ci)
                labels = model.predict(obj, categorical=ci)
            clustered = work.copy(); clustered["cluster"] = labels
            metrics = score_clustering(matrix[ix], np.asarray(labels)[ix])
            metrics.update({"algorithm": algorithm, "clusters": len(np.unique(labels)), "rows_clustered": len(labels), "evaluation_sample": len(ix), "smallest_cluster_pct": float(pd.Series(labels).value_counts().min()/len(labels)*100)})
            st.session_state[f"{segment.lower()}_result"] = clustered
            st.session_state[f"{segment.lower()}_metrics"] = metrics
            st.session_state[f"{segment.lower()}_features"] = features
            st.session_state[f"{segment.lower()}_model_name"] = algorithm
            history = st.session_state.get("model_history", [])
            history.append({"Segmentation": segment, "Algorithm": algorithm, "Features": len(features), "Clusters": metrics["clusters"], "Silhouette": metrics["silhouette"], "Davies-Bouldin": metrics["davies_bouldin"], "Sample Size": metrics["evaluation_sample"], "Smallest Cluster (%)": metrics["smallest_cluster_pct"]})
            st.session_state["model_history"] = history
            st.success("Clustering completed. Results are saved in this session.")
        except Exception as e:
            st.error(f"Clustering failed: {e}")
    result_key = f"{segment.lower()}_result"
    if result_key in st.session_state:
        clustered = st.session_state[result_key]
        metrics = st.session_state[f"{segment.lower()}_metrics"]
        st.divider()
        st.markdown(f"#### {segment} 2D Interactive Clustering")
        st.caption("PCA reduces the selected clustering features to two dimensions. Each colour represents a cluster. Use the toolbar to zoom, pan, select, and download the plot.")
        selected_features = st.session_state.get(f"{segment.lower()}_features", [])
        if len(selected_features) >= 2:
            try:
                _, viz_matrix, _, _ = prepare_matrix(clustered, selected_features)
                max_plot_points = 5000
                plot_idx = np.random.RandomState(42).choice(
                    len(viz_matrix), min(max_plot_points, len(viz_matrix)), replace=False
                )
                coords = PCA(n_components=2, random_state=42).fit_transform(viz_matrix[plot_idx])
                viz = pd.DataFrame({
                    "PCA 1": coords[:, 0],
                    "PCA 2": coords[:, 1],
                    "Cluster": clustered.iloc[plot_idx]["cluster"].astype(str).to_numpy(),
                    "Record Index": clustered.index.to_numpy()[plot_idx]
                })
                fig = px.scatter(
                    viz, x="PCA 1", y="PCA 2", color="Cluster",
                    hover_data={"Record Index": True, "PCA 1": ":.3f", "PCA 2": ":.3f"},
                    opacity=0.72, title=f"{segment} Segments – PCA 2D View",
                    color_discrete_sequence=px.colors.qualitative.Set1
                )
                fig.update_traces(marker={"size": 6})
                fig.update_layout(
                    height=650, template="plotly_white",
                    legend_title_text="Cluster",
                    xaxis_title="Principal Component 1",
                    yaxis_title="Principal Component 2",
                    dragmode="pan", margin={"l": 20, "r": 20, "t": 65, "b": 20}
                )
                st.plotly_chart(fig, use_container_width=True, config={
                    "displayModeBar": True, "scrollZoom": True,
                    "displaylogo": False, "responsive": True
                })
                st.caption(f"Showing {len(plot_idx):,} sampled records out of {len(clustered):,} clustered records. Cluster labels are calculated for the full dataset.")
            except Exception as plot_error:
                st.warning(f"Could not generate the 2D clustering plot: {plot_error}")
        else:
            st.info("Select at least two features to display the 2D clustering plot.")

        st.markdown("#### Clustering Evaluation")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Silhouette", "N/A" if pd.isna(metrics["silhouette"]) else f"{metrics['silhouette']:.4f}")
        m2.metric("Davies-Bouldin", "N/A" if pd.isna(metrics["davies_bouldin"]) else f"{metrics['davies_bouldin']:.4f}")
        m3.metric("Clusters", metrics["clusters"])
        m4.metric("Smallest Cluster", f"{metrics['smallest_cluster_pct']:.2f}%")

        st.markdown("#### Cluster Profile")
        prof = profile_table(clustered, segment)
        st.dataframe(prof, use_container_width=True)
        st.markdown("#### Cluster Assignments (first 100 records)")
        st.dataframe(clustered.head(100), use_container_width=True)
        st.download_button(
            f"Download {segment} Cluster Results",
            clustered.to_csv(index=False).encode("utf-8-sig"),
            f"{segment.lower()}_cluster_results.csv", "text/csv"
        )
        tuning_key = f"{segment.lower()}_tuning"
        if tuning_key in st.session_state:
            st.markdown("#### Hyperparameter Search Results (table only)")
            st.dataframe(st.session_state[tuning_key], use_container_width=True)

elif page == "Model Comparison":
    st.subheader("Model Comparison")
    history = st.session_state.get("model_history", [])
    if history:
        comp = pd.DataFrame(history)
        st.dataframe(comp, use_container_width=True)
        valid = comp.dropna(subset=["Silhouette"])
        if not valid.empty:
            st.plotly_chart(px.bar(valid, x="Algorithm", y="Silhouette", color="Segmentation", barmode="group", title="Silhouette Score by Model Run"), use_container_width=True)
        st.download_button("Download Model Comparison CSV", comp.to_csv(index=False).encode("utf-8-sig"), "model_comparison.csv", "text/csv")
        st.info("For a fair comparison, run algorithms with the same segmentation type, selected features, sample size and random state. Each execution is retained in this table.")
    else:
        st.info("Run the clustering algorithms from Booking Segmentation and Guest Segmentation. Each execution will be recorded here for comparison.")

elif page == "Recommendations & Export":
    st.subheader("Cluster-Based Management Recommendations")
    found = False
    for seg in ["Booking", "Guest"]:
        key = f"{seg.lower()}_result"
        if key not in st.session_state: continue
        found = True
        clustered = st.session_state[key]
        st.markdown(f"### {seg} Segmentation")
        for cid, group in clustered.groupby("cluster"):
            profile = group.mean(numeric_only=True)
            st.markdown(f"**Cluster {cid} · {len(group):,} bookings ({len(group)/len(clustered)*100:.1f}%)**")
            for rec in recommendations(profile, seg):
                st.write("- " + rec)
        st.download_button(f"Download {seg} Recommendations Data", profile_table(clustered, seg).to_csv(index=False).encode("utf-8-sig"), f"{seg.lower()}_cluster_profiles.csv", "text/csv", key=f"download_{seg}")
    if not found:
        st.info("先运行 Booking 或 Guest Segmentation，系统才有实际 Cluster Profile 可以生成建议。")

st.sidebar.divider()
st.sidebar.caption("Important: clustering identifies patterns, not causal effects. Recommendations are decision-support suggestions and should be checked against hotel operations.")
