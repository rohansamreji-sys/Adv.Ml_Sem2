"""Lab 7 - K-Means vs K-Medoids (Streamlit app)
Rohan Sam Reji | Reg. No: 2648544
Run:  python -m streamlit run Rohan_544_Lab7_app.py
Needs only: streamlit numpy pandas scikit-learn scipy matplotlib seaborn
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import streamlit as st
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score)
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

st.set_page_config(page_title="K-Means vs K-Medoids", page_icon="🍷", layout="wide")
PAL = ["#3b4cca", "#f2a541", "#2a9d8f", "#d9534f", "#7a5195", "#8c564b", "#17becf", "#7f7f7f", "#bcbd22", "#e377c2"]
SEED = 42


def pam(D, k):
    """Partitioning Around Medoids (BUILD + best-improvement SWAP) on a distance matrix D."""
    n = len(D)
    med = [int(np.argmin(D.sum(1)))]
    while len(med) < k:
        nearest = D[:, med].min(1)
        gain = np.maximum(nearest[:, None] - D, 0).sum(0)
        gain[med] = -1
        med.append(int(np.argmax(gain)))
    med = np.array(med)
    cost = D[:, med].min(1).sum()
    while True:
        best = (0.0, None, None)
        for i in range(k):
            base = D[:, np.delete(med, i)].min(1) if k > 1 else np.full(n, np.inf)
            cand = np.minimum(base[:, None], D).sum(0)
            cand[med] = np.inf
            c = int(np.argmin(cand))
            if cand[c] - cost < best[0] - 1e-12:
                best = (cand[c] - cost, i, c)
        if best[1] is None:
            break
        med[best[1]] = best[2]
        cost += best[0]
    labels = D[:, med].argmin(1)
    return med, labels, float(D[np.arange(n), med[labels]].sum())


def knee(ks, vals):
    """Elbow = point farthest from the straight line joining the first and last points."""
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0]); v = np.array(vals, float)
    y = (v - v.min()) / (v.max() - v.min())
    return ks[int(np.argmax(np.abs(y - (y[0] + (y[-1] - y[0]) * x))))]


@st.cache_data(show_spinner=False)
def sweep(X, metric, kmax=10):
    D = cdist(X, X, metric=metric)
    rows = []
    for k in range(2, kmax + 1):
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        _, lab, cost = pam(D, k)
        rows.append(dict(k=k, km_inertia=km.inertia_, km_sil=silhouette_score(X, km.labels_),
                         pam_cost=cost, pam_sil=silhouette_score(D, lab, metric="precomputed")))
    return pd.DataFrame(rows)


def inject(X, n_out, mag):
    if n_out == 0 or mag == 0:
        return X
    rng = np.random.default_rng(7)
    d = rng.choice([-1, 1], X.shape[1])
    return np.vstack([X, mag * d + rng.normal(0, .3, (n_out, X.shape[1]))])


def align(ref, other, k):
    M = np.array([[np.sum((ref == i) & (other == j)) for j in range(k)] for i in range(k)])
    r, c = linear_sum_assignment(-M)
    mp = {c[i]: r[i] for i in range(k)}
    return np.array([mp[l] for l in other]), mp


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Settings")
src = st.sidebar.radio("Dataset", ["Wine (built-in)", "Upload CSV"])
if src == "Wine (built-in)":
    w = load_wine(as_frame=True)
    raw = w.data.copy(); truth = w.target.values
else:
    up = st.sidebar.file_uploader("CSV file", type="csv")
    if up is None:
        st.info("Upload a CSV in the sidebar, or switch back to the Wine dataset."); st.stop()
    tmp = pd.read_csv(up).select_dtypes("number").dropna()
    cols = st.sidebar.multiselect("Numeric columns to cluster", list(tmp.columns), default=list(tmp.columns)[:8])
    if len(cols) < 2:
        st.warning("Select at least two columns."); st.stop()
    raw = tmp[cols].copy(); truth = None

k = st.sidebar.slider("Number of clusters (k)", 2, 10, 3)
metric = st.sidebar.selectbox("K-Medoids distance", ["euclidean", "cityblock"],
                              format_func=lambda m: "Euclidean" if m == "euclidean" else "Manhattan")
st.sidebar.markdown("**Outlier lab**")
n_out = st.sidebar.slider("Injected outliers", 0, 10, 0)
mag = st.sidebar.slider("Outlier distance (std devs)", 0.0, 12.0, 6.0, 0.5)

X0 = StandardScaler().fit_transform(raw.values)
X = inject(X0, n_out, mag)
n0 = len(X0)

D = cdist(X, X, metric=metric)
km = KMeans(k, n_init=20, random_state=SEED).fit(X)
med, mlab, mcost = pam(D, k)
mlab, mp = align(km.labels_, mlab, k)
med = np.array([med[[c for c in mp if mp[c] == i][0]] for i in range(k)])
pca = PCA(2, random_state=SEED).fit(X0)
Z = pca.transform(X)

st.title("K-Means vs K-Medoids Clustering")
st.caption("Lab Exercise 7 · MAI511-2 Advanced Machine Learning · Rohan Sam Reji · Reg. No 2648544")
if n_out:
    st.warning(f"{n_out} synthetic outliers injected at about {mag:g} standard deviations (shown as black dots).")

t1, t2, t3, t4 = st.tabs(["Choose k", "Clusters", "Compare", "Data"])

with t1:
    sw = sweep(X, metric)
    c1, c2, c3 = st.columns(3)
    ks = list(sw.k)
    kn = knee(ks, sw.km_inertia.values)
    f, a = plt.subplots(figsize=(4.2, 3.4)); a.plot(sw.k, sw.km_inertia, "o-", color=PAL[0]); a.axvline(kn, ls="--", color="grey")
    a.set(title=f"K-Means elbow (knee at k={kn})", xlabel="k", ylabel="Inertia (WCSS)"); c1.pyplot(f)
    f, a = plt.subplots(figsize=(4.2, 3.4)); a.plot(sw.k, sw.pam_cost, "o-", color=PAL[1])
    a.set(title="K-Medoids total distance", xlabel="k", ylabel="Cost"); c2.pyplot(f)
    f, a = plt.subplots(figsize=(4.2, 3.4)); a.plot(sw.k, sw.km_sil, "o-", color=PAL[0], label="K-Means")
    a.plot(sw.k, sw.pam_sil, "s-", color=PAL[1], label="K-Medoids"); a.axvline(k, ls=":", color="k")
    a.set(title="Silhouette score", xlabel="k"); a.legend(); c3.pyplot(f)
    st.success(f"Best silhouette: K-Means at k = {int(sw.k[sw.km_sil.idxmax()])}, K-Medoids at k = {int(sw.k[sw.pam_sil.idxmax()])}.")

with t2:
    c1, c2 = st.columns(2)
    for col, name, lab, ctr in [(c1, "K-Means (centroids ★)", km.labels_, pca.transform(km.cluster_centers_)),
                                (c2, "K-Medoids (medoids ◆)", mlab, pca.transform(X[med]))]:
        f, a = plt.subplots(figsize=(5.2, 4.2))
        a.scatter(Z[:, 0], Z[:, 1], c=[PAL[i] for i in lab], s=28, alpha=.8, edgecolor="white", lw=.3)
        if n_out:
            a.scatter(Z[n0:, 0], Z[n0:, 1], c="k", s=36, marker="o")
        a.scatter(ctr[:, 0], ctr[:, 1], c=PAL[:k], s=320, marker="*" if "Means" in name else "D", edgecolor="black", lw=1.6, zorder=5)
        a.set(title=name, xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%})", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
        col.pyplot(f)
    st.subheader("Cluster centres (original units)")
    sc = StandardScaler().fit(raw.values)
    cen = pd.DataFrame(sc.inverse_transform(km.cluster_centers_), columns=raw.columns).round(2)
    cen.insert(0, "size", np.bincount(km.labels_, minlength=k)); cen.index.name = "K-Means centroid"
    st.dataframe(cen)
    mm = pd.DataFrame(sc.inverse_transform(X[med]), columns=raw.columns).round(2)
    mm.insert(0, "row in data", med); mm.insert(1, "size", np.bincount(mlab, minlength=k)); mm.index.name = "K-Medoids medoid"
    st.dataframe(mm)
    st.caption("A medoid is a real observation (see its row number); a centroid is an average and need not exist in the data.")

with t3:
    def scores(lab):
        return dict(sil=silhouette_score(X, lab), db=davies_bouldin_score(X, lab), ch=calinski_harabasz_score(X, lab))
    a, b = scores(km.labels_), scores(mlab)
    tab = pd.DataFrame({"K-Means": [a["sil"], a["db"], a["ch"]], "K-Medoids": [b["sil"], b["db"], b["ch"]]},
                       index=["Silhouette (higher better)", "Davies-Bouldin (lower better)", "Calinski-Harabasz (higher better)"]).round(3)
    win = ["K-Means" if (a["sil"] >= b["sil"]) else "K-Medoids", "K-Means" if a["db"] <= b["db"] else "K-Medoids",
           "K-Means" if a["ch"] >= b["ch"] else "K-Medoids"]
    tab["Better"] = win
    st.dataframe(tab)
    m = st.columns(3)
    m[0].metric("Agreement between the two (ARI)", f"{adjusted_rand_score(km.labels_, mlab):.3f}")
    if truth is not None and n_out == 0:
        m[1].metric("K-Means vs true variety (ARI)", f"{adjusted_rand_score(truth, km.labels_):.3f}")
        m[2].metric("K-Medoids vs true variety (ARI)", f"{adjusted_rand_score(truth, mlab):.3f}")
        st.caption("True wine varieties were NOT used for clustering; they are only used here to check the result.")
    if n_out:
        km0 = KMeans(k, n_init=20, random_state=SEED).fit(X0)
        D0 = cdist(X0, X0, metric=metric); med0, _, _ = pam(D0, k)
        r, c = linear_sum_assignment(cdist(km0.cluster_centers_, km.cluster_centers_))
        shift_c = cdist(km0.cluster_centers_, km.cluster_centers_)[r, c].mean()
        r, c = linear_sum_assignment(cdist(X0[med0], X[med]))
        shift_m = cdist(X0[med0], X[med])[r, c].mean()
        st.subheader("How far did the centres move after adding outliers?")
        st.dataframe(pd.DataFrame({"Mean shift (std-dev units)": [shift_c, shift_m]}, index=["K-Means centroids", "K-Medoids medoids"]).round(3))

with t4:
    st.write(f"{raw.shape[0]} rows × {raw.shape[1]} features. Features are standardised before clustering (mean 0, std 1).")
    st.dataframe(raw.describe().T.round(2))
    f, a = plt.subplots(figsize=(8, 3.2)); sns.boxplot(data=pd.DataFrame(X0, columns=raw.columns), orient="h", ax=a, color="#c9d1f2", fliersize=3)
    a.set_title("Standardised features: points beyond the whiskers are outliers"); st.pyplot(f)
