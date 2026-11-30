"""Extra descriptive statistics and figures for Chapter 4 (Analysis).

Runs on the final cleaned dataset (train + val + test = 144,466 rows) produced by
notebooks 01-02. CPU only. Usage: python ch4_extra_eda.py
Prints all numbers used in Chapter 4 and saves new figures to en/figures/eda/.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
FIG_DIR = ROOT / "en" / "figures" / "eda"
ORDER = ["positive", "neutral", "negative"]
PALETTE = {"positive": "#3b6ea5", "neutral": "#9aa5b1", "negative": "#c0504d"}
sns.set_theme(style="whitegrid")

parts = {n: pd.read_csv(SPLIT_DIR / f"{n}.csv", keep_default_na=False) for n in ("train", "val", "test")}
df = pd.concat(parts.values(), ignore_index=True)
N = len(df)
print(f"Final dataset: {N:,} rows")


def section(t):
    print("\n" + "=" * 8, t, "=" * 8)


def cramers_v(ct):
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return chi2, p, dof, v


# ---------------------------------------------------------------- split
section("Class distribution per split")
tab = pd.DataFrame({n: d["sentiment"].value_counts().reindex(ORDER) for n, d in parts.items()})
tab["full"] = df["sentiment"].value_counts().reindex(ORDER)
print(tab)
print((tab / tab.sum() * 100).round(2))

# ---------------------------------------------------------------- rate
section("Rate distribution")
rc = df["rate"].value_counts().sort_index()
print(pd.DataFrame({"n": rc, "pct": (rc / N * 100).round(1)}))
ct_rate = pd.crosstab(df["rate"], df["sentiment"])[ORDER]
print(ct_rate)
chi2, p, dof, v = cramers_v(ct_rate)
print(f"Rate x Sentiment: chi2={chi2:,.0f}, dof={dof}, p={p:.3g}, Cramer's V={v:.3f}")
agree = ((df.rate >= 4) & (df.sentiment == "positive")) | ((df.rate <= 2) & (df.sentiment == "negative")) | ((df.rate == 3) & (df.sentiment == "neutral"))
print(f"Rule 4-5=pos,3=neu,1-2=neg agrees with label: {agree.mean():.1%}")
print("Share of neutral labels by rate:", (ct_rate["neutral"] / ct_rate["neutral"].sum() * 100).round(1).to_dict())

# ---------------------------------------------------------------- price
section("Price")


def clean_price(s):
    m = re.search(r"(\d+(?:\.\d+)?)\s*$", str(s).replace(",", ""))
    return float(m.group(1)) if m else np.nan


df["price"] = df["product_price"].map(clean_price)
bad_sym = ~df["product_price"].astype(str).str.replace(",", "").str.fullmatch(r"\d+(\.\d+)?")
print(f"Price strings with mis-encoded prefix: {bad_sym.sum():,} ({bad_sym.mean():.1%}); unparsed: {df.price.isna().sum()}")
print(df["price"].describe().round(0))
print(f"skewness raw={stats.skew(df.price.dropna()):.2f}, log1p={stats.skew(np.log1p(df.price.dropna())):.2f}")
print("Median price by class:", df.groupby("sentiment")["price"].median().reindex(ORDER).to_dict())
kw = stats.kruskal(*[df.loc[df.sentiment == c, "price"].dropna() for c in ORDER])
print(f"Kruskal-Wallis price ~ sentiment: H={kw.statistic:.1f}, p={kw.pvalue:.3g}")
edges = [299, 699, 2190, 7999]
labels = ["very low\n(≤₹299)", "low\n(₹300–699)", "medium\n(₹700–2,190)", "high\n(₹2,191–7,999)", "very high\n(>₹7,999)"]
df["bucket"] = pd.cut(df["price"], [-1] + edges + [np.inf], labels=labels)
ct_price = pd.crosstab(df["bucket"], df["sentiment"])[ORDER]
print(ct_price)
print((pd.crosstab(df["bucket"], df["sentiment"], normalize="index")[ORDER] * 100).round(1))
chi2, p, dof, v = cramers_v(ct_price)
print(f"Price bucket x Sentiment: chi2={chi2:,.0f}, dof={dof}, p={p:.3g}, Cramer's V={v:.3f}")

# ---------------------------------------------------------------- products
section("Products")


def clean_name(s):  # same cleaning as notebook 05: drop mojibake so variants of one product merge
    s = str(s).encode("ascii", "ignore").decode().replace("?", " ").replace("(", " (")
    return re.sub(r"\s+", " ", s).strip()


df["product"] = df["product_name"].map(clean_name)
print(f"Distinct raw product names: {df.product_name.nunique():,} -> after cleaning: {df['product'].nunique():,}")
g = df.groupby("product")
sizes = g.size().sort_values(ascending=False)
print(f"Distinct products: {len(sizes):,}")
print(sizes.describe().round(1))
print(f"Top 10 products share: {sizes.head(10).sum() / N:.1%}; top 100: {sizes.head(100).sum() / N:.1%}")
print(f"Products with <10 reviews: {(sizes < 10).sum()}")
garbled = df["product_name"].astype(str).str.contains(r"\?{3,}")
print(f"Product names with '???' runs: {garbled.sum():,} ({garbled.mean():.1%})")
pos_share = g["sentiment"].apply(lambda s: (s == "positive").mean())
big = pos_share[sizes[sizes >= 50].index]
print(f"Products with >=50 reviews: {len(big)}; positive share across them: min={big.min():.2f} median={big.median():.2f} max={big.max():.2f}")
ct_prod = pd.crosstab(df.loc[df["product"].isin(big.index), "product"], df["sentiment"])
chi2, p, dof, v = cramers_v(ct_prod)
print(f"Product (>=50 reviews) x Sentiment: chi2={chi2:,.0f}, dof={dof}, p={p:.3g}, Cramer's V={v:.3f}")
maj = g["sentiment"].agg(lambda s: s.value_counts().index[0])
print(f"In-sample product-majority rule accuracy: {(df["product"].map(maj) == df.sentiment).mean():.1%}")

# ---------------------------------------------------------------- text length
section("Text length by class")
df["n_words"] = df["text"].astype(str).str.split().apply(len)
df["review_missing"] = df["review_text"].astype(str).str.strip().eq("")
df["summary_missing"] = df["summary_text"].astype(str).str.strip().eq("")
print(df.groupby("sentiment")["n_words"].describe().reindex(ORDER).round(1))
kw = stats.kruskal(*[df.loc[df.sentiment == c, "n_words"] for c in ORDER])
print(f"Kruskal-Wallis length ~ sentiment: H={kw.statistic:.1f}, p={kw.pvalue:.3g}")
print(f"Review blank (was 'Nan'): {df.review_missing.sum():,}; summary blank: {df.summary_missing.sum():,}")
print("Review blank by class %:", (df.groupby("sentiment")["review_missing"].mean() * 100).reindex(ORDER).round(1).to_dict())
print(f"Inputs <=3 words: {(df.n_words <= 3).mean():.1%}; >50 words: {(df.n_words > 50).mean():.1%}")

# ---------------------------------------------------------------- vocabulary
section("Vocabulary and language")
tok = df["text"].astype(str).str.lower().str.findall(r"[a-z']+")
vocab = Counter(w for ws in tok for w in ws)
print(f"Vocabulary size (lower-cased word types): {len(vocab):,}; hapax: {sum(1 for c in vocab.values() if c == 1):,}")
nonascii = df["text"].astype(str).str.contains(r"[^\x00-\x7F]")
print(f"Inputs containing non-ASCII characters (emoji etc.): {nonascii.mean():.1%}")
neg_re = r"\b(not|no|never|dont|don't|didnt|didn't|doesnt|doesn't|isnt|isn't|wont|won't|cant|can't|nothing)\b"
contr_re = r"\b(but|however|though|although)\b"
low = df["text"].astype(str).str.lower()
df["has_neg"] = low.str.contains(neg_re)
df["has_contr"] = low.str.contains(contr_re)
print("Negation % by class:", (df.groupby("sentiment")["has_neg"].mean() * 100).reindex(ORDER).round(1).to_dict())
print("Contrast % by class:", (df.groupby("sentiment")["has_contr"].mean() * 100).reindex(ORDER).round(1).to_dict())

STOP = set("""a an the and or of to in on for with is it this that was are be as at by from i my me we our you your
its it's so very product item one get got also has have had just if they them their which will can would
all am been than then there these those were what when who how than too more much only use using used s""".split())
NEG_KEEP = {"not", "no", "never", "but", "bad", "good"}
for c in ORDER:
    cnt = Counter(w for ws in tok[df.sentiment == c] for w in ws if w not in STOP or w in NEG_KEEP)
    print(f"Top words [{c}]:", ", ".join(f"{w}({n})" for w, n in cnt.most_common(15)))

# distinctive words: log-odds with informative Dirichlet prior (Monroe et al., 2008), simplified
section("Distinctive words (log-odds ratio, smoothed)")
cls_counts = {c: Counter(w for ws in tok[df.sentiment == c] for w in ws) for c in ORDER}
tot = sum(vocab.values())
top_dist = {}
for c in ORDER:
    a = cls_counts[c]
    b = Counter()
    for o in ORDER:
        if o != c:
            b.update(cls_counts[o])
    na, nb = sum(a.values()), sum(b.values())
    scores = {}
    for w, f in vocab.items():
        if f < 50:
            continue
        prior = 1000 * f / tot
        la = np.log((a[w] + prior) / (na + 1000 - a[w] - prior))
        lb = np.log((b[w] + prior) / (nb + 1000 - b[w] - prior))
        var = 1 / (a[w] + prior) + 1 / (b[w] + prior)
        scores[w] = (la - lb) / np.sqrt(var)
    best = sorted(scores, key=scores.get, reverse=True)[:12]
    top_dist[c] = [(w, scores[w]) for w in best]
    print(c, ", ".join(f"{w}({scores[w]:.1f})" for w in best))

section("Example neutral and 3-star reviews")
ex = df[df.sentiment == "neutral"].sample(8, random_state=1)[["rate", "text"]]
for r in ex.itertuples():
    print(f"  [{r.rate}*] {r.text[:110]}")

# ---------------------------------------------------------------- figures
FIG_DIR.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(6.5, 4))
counts = df["sentiment"].value_counts().reindex(ORDER)
ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in ORDER], width=0.6)
for i, v in enumerate(counts.values):
    ax.text(i, v + N * 0.01, f"{v:,}\n({v / N:.1%})", ha="center", fontsize=9.5)
ax.set_ylim(0, counts.max() * 1.18)
ax.set_ylabel("Number of reviews"); ax.set_title(f"Class Distribution of the Final Dataset (n = {N:,})")
plt.tight_layout(); plt.savefig(FIG_DIR / "class_distribution_final.png", dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(7.5, 4))
pct = pd.crosstab(df["bucket"], df["sentiment"], normalize="index")[ORDER] * 100
pct.plot(kind="bar", stacked=True, ax=ax, color=[PALETTE[c] for c in ORDER], width=0.7)
for i, row in enumerate(pct.itertuples(index=False)):
    ax.text(i, row[0] / 2, f"{row[0]:.0f}%", ha="center", va="center", color="white", fontsize=9)
    ax.text(i, 100 - row[2] / 2, f"{row[2]:.0f}%", ha="center", va="center", color="white", fontsize=9)
ax.set_ylabel("Share of reviews (%)"); ax.set_xlabel("Price bucket (train-set quantiles)")
ax.set_title("Sentiment Distribution by Price Bucket")
ax.tick_params(axis="x", rotation=0, labelsize=8.5)
ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "sentiment_by_price_bucket.png", dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
for c in ORDER:
    sns.kdeplot(np.log10(df.loc[df.sentiment == c, "price"].dropna()), ax=ax, label=c, color=PALETTE[c], lw=1.8, common_norm=False)
ticks = [100, 300, 1000, 3000, 10000, 30000, 100000]
ax.set_xticks(np.log10(ticks)); ax.set_xticklabels([f"₹{t:,}" for t in ticks], fontsize=8.5)
ax.set_xlabel("Product price (log scale)"); ax.set_ylabel("Density")
ax.set_title("Product Price Distribution by Sentiment Class"); ax.legend()
plt.tight_layout(); plt.savefig(FIG_DIR / "price_distribution_by_class.png", dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=df.assign(w=df.n_words.clip(upper=60)), x="sentiment", y="w", order=ORDER, hue="sentiment",
            palette=PALETTE, legend=False, ax=ax, fliersize=1.5)
ax.set_xlabel(""); ax.set_ylabel("Words in model input (clipped at 60)")
ax.set_title("Input Text Length by Sentiment Class")
plt.tight_layout(); plt.savefig(FIG_DIR / "text_length_by_class.png", dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
cum = sizes.cumsum() / N * 100
ax.plot(np.arange(1, len(cum) + 1), cum.values, color="#3b6ea5", lw=2)
for k in (10, 100):
    ax.axvline(k, ls="--", color="grey", lw=0.8)
    ax.text(k * 1.1, cum.iloc[k - 1] - 8, f"top {k}: {cum.iloc[k - 1]:.0f}%", fontsize=8.5)
ax.set_xscale("log"); ax.set_xlabel("Number of products (ranked by review count, log scale)")
ax.set_ylabel("Cumulative share of reviews (%)"); ax.set_title("Concentration of Reviews across Products")
plt.tight_layout(); plt.savefig(FIG_DIR / "product_review_concentration.png", dpi=160); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(10, 4))
for ax, c in zip(axes, ORDER):
    words, sc = zip(*top_dist[c][:10])
    ax.barh(list(words)[::-1], list(sc)[::-1], color=PALETTE[c])
    ax.set_title(c.capitalize()); ax.set_xlabel("z-score")
fig.suptitle("Most Distinctive Words per Class (smoothed log-odds ratio)")
plt.tight_layout(); plt.savefig(FIG_DIR / "distinctive_words_by_class.png", dpi=160); plt.close()
print("\nFigures saved to", FIG_DIR)
