code = '''import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PROFILE_IMAGE_URL = "https://i.postimg.cc/ZK2cj1wf/Arfan-2.jpg"
st.set_page_config(page_title="Online Shoppers K-Means Clustering", layout="wide")

# Sidebar Profile Card
with st.sidebar:
    st.markdown("### Author Profile")
    try:
        st.image(PROFILE_IMAGE_URL, use_container_width=True)
    except Exception:
        st.warning("Could not load profile image.")
    st.markdown(
        """
        **Mohammed Arfan**  
        Parami University  
        Statistics and Data Science  
        Class of 2028
        """
    )
    st.caption("Online Shoppers Intention — K-Means Clustering")
st.write(
    "Interactive Streamlit app aligned with the K-Means clustering notebook workflow "
    "(Duplicate Removal, Feature Selection, StandardScaler, Elbow & Silhouette Selection, "
    "Before vs. After Clustering, PCA Projection, Segment Profiling, and Session Prediction)."
)

FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

DEFAULT_CLUSTER_NAMES = {
    0: "High-Bounce Window Shoppers",
    1: "Standard Browsers",
    2: "Deep-Engagement Buyers",
}


# 1. Load & Clean Dataset
@st.cache_data
def load_and_clean_data(uploaded_file=None):
    if uploaded_file is not None:
        df_raw = pd.read_csv(uploaded_file)
    else:
        df_raw = pd.read_csv("online_shoppers_intention.csv")

    duplicates_count = int(df_raw.duplicated().sum())
    df_clean = df_raw.drop_duplicates().reset_index(drop=True)
    X = df_clean[FEATURES].copy()
    y = df_clean["Revenue"].astype(int) if "Revenue" in df_clean.columns else None
    return df_raw, df_clean, X, y, duplicates_count


@st.cache_resource
def load_saved_artifacts(pkl_path="kmeans_model.pkl"):
    try:
        return joblib.load(pkl_path)
    except Exception:
        return None


uploaded_file = None
random_state = 42

try:
    df_raw, df_clean, X, y, duplicates_count = load_and_clean_data(uploaded_file)
except FileNotFoundError:
    st.error("Could not find 'online_shoppers_intention.csv' in the project folder.")
    st.stop()
except KeyError as e:
    st.error(f"Dataset is missing required behavioral columns: {e}")
    st.stop()

saved_artifacts = load_saved_artifacts("kmeans_model.pkl")
has_valid_artifacts = (
    isinstance(saved_artifacts, dict)
    and "kmeans" in saved_artifacts
    and "scaler" in saved_artifacts
    and "features" in saved_artifacts
)

if has_valid_artifacts:
    kmeans = saved_artifacts["kmeans"]
    scaler = saved_artifacts["scaler"]
    feature_cols = saved_artifacts["features"]
    X = df_clean[feature_cols].copy()
    X_scaled = scaler.transform(X)
    pca = saved_artifacts.get("pca")
    if pca is None:
        pca = PCA(n_components=2, random_state=random_state).fit(X_scaled)
    X_pca = pca.transform(X_scaled)
    n_clusters = int(kmeans.n_clusters)
    cluster_names = saved_artifacts.get(
        "cluster_names",
        {i: DEFAULT_CLUSTER_NAMES.get(i, f"Cluster {i}") for i in range(n_clusters)},
    )
else:
    n_clusters = 3
    feature_cols = FEATURES
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    kmeans.fit(X_scaled)
    cluster_names = {
        i: DEFAULT_CLUSTER_NAMES.get(i, f"Cluster {i}")
        for i in range(n_clusters)
    }

df_clustered = df_clean.copy()
df_clustered["cluster"] = kmeans.predict(X_scaled)
df_clustered["segment"] = df_clustered["cluster"].map(cluster_names)
sil_score = float(silhouette_score(X_scaled, df_clustered["cluster"]))

# Tabs organizing the notebook cells
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Data & EDA",
    "2. Optimal K (Elbow & Silhouette)",
    "3. Clustering & PCA Visuals",
    "4. Cluster Profiling & Segments",
    "5. Predict Session Segment",
])

with tab1:
    st.subheader("Dataset Inspection, Preprocessing & Exploratory Analysis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows", f"{df_raw.shape[0]:,}")
    c2.metric("Duplicates Removed", f"{duplicates_count:,}")
    c3.metric("Cleaned Rows", f"{df_clean.shape[0]:,}")
    c4.metric("Selected Features", len(feature_cols))

    st.write("**Selected Behavioral Features (`X.head()`):**")
    st.dataframe(X.head(), use_container_width=True)

    st.write("**Summary Statistics (`X.describe().T`):**")
    st.dataframe(X.describe().T, use_container_width=True)

    st.divider()
    st.write("**Distribution of Main Session & Page Metrics (Before Clustering):**")
    plot_cols = [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration",
        "BounceRates", "ExitRates",
    ]
    fig_dist, axes = plt.subplots(2, 4, figsize=(18, 7.5))
    for ax, col in zip(axes.ravel(), plot_cols):
        sns.histplot(df_clean[col], bins=30, kde=True, ax=ax, color="steelblue")
        ax.set_title(col)
    plt.tight_layout()
    st.pyplot(fig_dist)

    st.write("**Top 4 Correlated Feature Pairs:**")
    pairs_to_plot = [
        ("BounceRates", "ExitRates"),
        ("ProductRelated", "ProductRelated_Duration"),
        ("Administrative", "Administrative_Duration"),
        ("Informational", "Informational_Duration"),
    ]
    fig_corr, axes_c = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (a, b) in zip(axes_c.ravel(), pairs_to_plot):
        r = df_clean[a].corr(df_clean[b])
        sns.regplot(
            data=df_clean,
            x=a,
            y=b,
            ax=ax,
            scatter_kws={"alpha": 0.25, "s": 15},
            line_kws={"color": "red"},
        )
        ax.set_title(f"{a} vs {b}  (r = {r:.2f})")
    plt.tight_layout()
    st.pyplot(fig_corr)

with tab2:
    st.subheader("Choosing the Optimal Number of Clusters (K = 2..7)")

    @st.cache_data
    def compute_k_metrics(scaled_data, seed):
        k_range = list(range(2, 8))
        inertias, silhouettes = [], []
        for k in k_range:
            km = KMeans(n_clusters=k, n_init=10, random_state=seed)
            labels = km.fit_predict(scaled_data)
            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(scaled_data, labels))
        return pd.DataFrame({"K": k_range, "Inertia": inertias, "Silhouette": silhouettes})

    results = compute_k_metrics(X_scaled, int(random_state))

    col_k1, col_k2 = st.columns([2, 1])
    with col_k1:
        fig_k, ax_k = plt.subplots(1, 2, figsize=(13, 4.8))
        ax_k[0].plot(results.K, results.Inertia, "o-", color="tab:blue")
        ax_k[0].set_title("Elbow Method")
        ax_k[0].set_xlabel("Number of clusters (K)")
        ax_k[0].set_ylabel("Inertia (WCSS)")

        ax_k[1].plot(results.K, results.Silhouette, "o-", color="tab:green")
        ax_k[1].set_title("Silhouette Score")
        ax_k[1].set_xlabel("Number of clusters (K)")
        ax_k[1].set_ylabel("Average silhouette")

        for a in ax_k:
            a.axvline(int(n_clusters), color="red", linestyle="--", alpha=0.6, label=f"chosen K = {n_clusters}")
            a.legend()
        plt.tight_layout()
        st.pyplot(fig_k)

    with col_k2:
        st.write("**Evaluation Table:**")
        st.dataframe(results.style.format({"Inertia": "{:,.1f}", "Silhouette": "{:.3f}"}), use_container_width=True)
        st.info(f"Active Model (`K = {n_clusters}`): Silhouette Score = **{sil_score:.3f}** | Inertia = **{kmeans.inertia_:,.1f}**")

with tab3:
    st.subheader(f"Before vs. After Clustering & PCA Projection (K = {n_clusters})")

    fig_ba, ax_ba = plt.subplots(1, 2, figsize=(15, 5.5))
    ax_ba[0].scatter(df_clustered["ProductRelated"], df_clustered["PageValues"], s=20, alpha=0.4, color="grey")
    ax_ba[0].set_title("BEFORE clustering")

    sns.scatterplot(
        data=df_clustered,
        x="ProductRelated",
        y="PageValues",
        hue="segment",
        palette="Set1",
        s=25,
        alpha=0.8,
        ax=ax_ba[1],
    )
    ax_ba[1].set_title(f"AFTER clustering (K-Means, K={n_clusters})")

    for a in ax_ba:
        a.set_xlabel("Product Related Pages")
        a.set_ylabel("Page Values")
    plt.tight_layout()
    st.pyplot(fig_ba)

    st.divider()
    col_p1, col_p2 = st.columns([2, 1])
    with col_p1:
        centroids_pca = pca.transform(kmeans.cluster_centers_)
        var_explained = pca.explained_variance_ratio_.sum() * 100

        fig_pca, ax_pca = plt.subplots(figsize=(9, 6))
        sns.scatterplot(
            x=X_pca[:, 0],
            y=X_pca[:, 1],
            hue=df_clustered["segment"],
            palette="Set1",
            s=25,
            alpha=0.75,
            ax=ax_pca,
        )
        ax_pca.scatter(
            centroids_pca[:, 0],
            centroids_pca[:, 1],
            c="black",
            marker="X",
            s=250,
            label="Centroids",
        )
        ax_pca.set_title(f"Shopper Clusters in PCA Space (Variance Explained: {var_explained:.1f}%)")
        ax_pca.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax_pca.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax_pca.legend(title="Segment")
        plt.tight_layout()
        st.pyplot(fig_pca)

    with col_p2:
        st.write("**Cluster Sizes:**")
        counts_df = (
            df_clustered.groupby(["cluster", "segment"])
            .size()
            .reset_index(name="sessions")
        )
        counts_df["share_%"] = (counts_df["sessions"] / len(df_clustered) * 100).round(1)
        st.dataframe(counts_df, use_container_width=True)

        fig_bar, ax_bar = plt.subplots(figsize=(5, 3.8))
        sns.barplot(data=counts_df, x="cluster", y="sessions", palette="Set1", ax=ax_bar)
        ax_bar.set_title("Sessions per Cluster")
        ax_bar.set_xlabel("Cluster ID")
        ax_bar.set_ylabel("Session Count")
        plt.tight_layout()
        st.pyplot(fig_bar)

with tab4:
    st.subheader("Cluster Profiling & Segment Interpretation")

    profile = df_clustered.groupby("cluster")[feature_cols].mean().round(3)
    profile["sessions"] = df_clustered["cluster"].value_counts().sort_index()
    profile["share_%"] = (profile["sessions"] / len(df_clustered) * 100).round(1)
    if "Revenue" in df_clustered.columns:
        profile["revenue_rate_%"] = (df_clustered.groupby("cluster")["Revenue"].mean() * 100).round(1)
    profile["segment"] = profile.index.map(cluster_names)

    st.write("**Mean Behavioral Profile per Cluster:**")
    st.dataframe(profile, use_container_width=True)

    st.write("**Average Session Behavior per Shopper Segment:**")
    key_metrics = ["ProductRelated", "ProductRelated_Duration", "BounceRates", "PageValues"]
    fig_seg, axes_s = plt.subplots(2, 2, figsize=(12, 7))
    seg_means = df_clustered.groupby("segment")[key_metrics].mean()
    for ax, metric in zip(axes_s.ravel(), key_metrics):
        seg_means[metric].plot(kind="bar", ax=ax, color="steelblue", rot=15)
        ax.set_title(metric)
        ax.set_xlabel("")
    plt.tight_layout()
    st.pyplot(fig_seg)

    st.write("**Inspect Sample Sessions by Segment:**")
    selected_seg = st.selectbox("Select Segment", list(cluster_names.values()))
    st.dataframe(df_clustered[df_clustered["segment"] == selected_seg].head(20), use_container_width=True)

with tab5:
    st.subheader("Predict Segment for a New Shopper Session")

    pred_mode = st.radio(
        "Choose Input Method:",
        ["Enter Custom Session Metrics", "Select Existing Row from Cleaned Dataset"],
    )

    if pred_mode == "Select Existing Row from Cleaned Dataset":
        row_idx = st.slider("Row Index", min_value=0, max_value=len(X) - 1, value=0, step=1)
        sample_data = X.iloc[[int(row_idx)]]
        st.write("**Selected Session Features:**")
        st.dataframe(sample_data, use_container_width=True)
    else:
        st.write("**Enter Session Behavioral Values (defaults set to dataset medians):**")
        preset = st.selectbox(
            "Quick Preset Examples (from Notebook Cell 13):",
            [
                "Custom / Dataset Medians",
                "Quick Bounce Visitor",
                "Regular Shopper",
                "Engaged High-Intent Buyer",
            ],
        )

        presets_map = {
            "Quick Bounce Visitor": [0.0, 0.0, 0.0, 0.0, 2.0, 30.0, 0.18, 0.20, 0.0, 0.0],
            "Regular Shopper": [2.0, 50.0, 0.0, 0.0, 22.0, 800.0, 0.01, 0.03, 5.0, 0.0],
            "Engaged High-Intent Buyer": [7.0, 300.0, 2.0, 200.0, 95.0, 3800.0, 0.005, 0.02, 12.0, 0.0],
        }

        input_vals = {}
        cols = st.columns(5)
        for idx, col_name in enumerate(feature_cols):
            col_min = float(X[col_name].min())
            col_max = float(X[col_name].max())
            if preset in presets_map:
                default_val = float(presets_map[preset][idx])
            else:
                default_val = float(X[col_name].median())
            default_val = min(max(default_val, col_min), col_max)
            is_rate = "Rate" in col_name or col_name == "SpecialDay"
            input_vals[col_name] = cols[idx % 5].slider(
                col_name,
                min_value=col_min,
                max_value=col_max,
                value=default_val,
                step=0.0001 if is_rate else 1.0,
                format="%.4f" if is_rate else "%.2f",
            )
        sample_data = pd.DataFrame([input_vals])

    if st.button("Predict Shopper Segment", type="primary"):
        scaled_sample = scaler.transform(sample_data[feature_cols])
        cluster_id = int(kmeans.predict(scaled_sample)[0])
        segment_label = cluster_names.get(cluster_id, f"Cluster {cluster_id}")
        st.success(f"Predicted Cluster: **{cluster_id}** — **{segment_label}**")
'''

with open("MdArfan_App_v3.py", "w") as f:
    f.write(code)

assert "<" not in code and "unsafe_allow_html" not in code and "number_input" not in code
print("Saved MdArfan_App_v3.py cleanly.")
