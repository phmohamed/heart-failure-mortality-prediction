"""Heart failure mortality prediction, models written from scratch with numpy (no scikit-learn).
Data: UCI Heart Failure Clinical Records (299 patients, 96 deaths)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
df = pd.read_csv("data/heart_failure_clinical_records_dataset.csv")
y = df.DEATH_EVENT.values
# 'time' is the follow-up period. People who died early have short follow-up, so it leaks the outcome. Leave it out.
feats = [c for c in df.columns if c not in ("DEATH_EVENT", "time")]
X = df[feats].values.astype(float)

def auc(y, p):
    r = pd.Series(p).rank().values
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def brier(y, p): return float(np.mean((p - y) ** 2))

# ---------- logistic regression, L2, Newton's method ----------
class Logit:
    def __init__(self, lam=1.0): self.lam = lam
    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        w = np.zeros(Z.shape[1]); R = self.lam * np.eye(Z.shape[1]); R[0, 0] = 0
        for _ in range(50):
            p = 1 / (1 + np.exp(-Z @ w))
            g = Z.T @ (p - y) + R @ w
            H = Z.T @ (Z * (p * (1 - p))[:, None]) + R
            step = np.linalg.solve(H, g); w -= step
            if np.abs(step).max() < 1e-8: break
        self.w = w; return self
    def predict(self, X):
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        return 1 / (1 + np.exp(-Z @ self.w))

# ---------- gradient boosting with depth-2 regression trees, log loss ----------
def best_split(X, g, h, lam, min_leaf=5):
    best = (0, None, None); G, H = g.sum(), h.sum(); base = G * G / (H + lam)
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j]); xs, gs, hs = X[o, j], np.cumsum(g[o]), np.cumsum(h[o])
        for i in range(min_leaf - 1, len(xs) - min_leaf):
            if xs[i] == xs[i + 1]: continue
            gl, hl = gs[i], hs[i]; gr, hr = G - gl, H - hl
            gain = gl * gl / (hl + lam) + gr * gr / (hr + lam) - base
            if gain > best[0]: best = (gain, j, (xs[i] + xs[i + 1]) / 2)
    return best

def build(X, g, h, depth, lam):
    if depth == 0 or len(g) < 12: return ("leaf", -g.sum() / (h.sum() + lam))
    gain, j, t = best_split(X, g, h, lam)
    if j is None: return ("leaf", -g.sum() / (h.sum() + lam))
    m = X[:, j] <= t
    return ("node", j, t, build(X[m], g[m], h[m], depth - 1, lam), build(X[~m], g[~m], h[~m], depth - 1, lam))

def tree_pred(t, X):
    if t[0] == "leaf": return np.full(len(X), t[1])
    m = X[:, t[1]] <= t[2]; out = np.empty(len(X))
    out[m] = tree_pred(t[3], X[m]); out[~m] = tree_pred(t[4], X[~m]); return out

class GBM:
    def __init__(self, n=60, lr=0.1, depth=2, lam=5.0, sub=0.8): self.n, self.lr, self.depth, self.lam, self.sub = n, lr, depth, lam, sub
    def fit(self, X, y):
        p0 = y.mean(); self.b = np.log(p0 / (1 - p0)); f = np.full(len(y), self.b); self.trees = []
        for _ in range(self.n):
            idx = rng.random(len(y)) < self.sub
            p = 1 / (1 + np.exp(-f)); g, h = p - y, p * (1 - p)
            t = build(X[idx], g[idx], h[idx], self.depth, self.lam); self.trees.append(t)
            f += self.lr * tree_pred(t, X)
        return self
    def predict(self, X):
        f = np.full(len(X), self.b)
        for t in self.trees: f += self.lr * tree_pred(t, X)
        return 1 / (1 + np.exp(-f))

# ---------- repeated stratified 5-fold CV ----------
def folds(y, k, rs):
    idx = [rs.permutation(np.where(y == c)[0]) for c in (0, 1)]
    f = [[] for _ in range(k)]
    for part in idx:
        for i, v in enumerate(part): f[i % k].append(v)
    return [np.array(a) for a in f]

def cv(make, Xm, reps=10, k=5):
    aucs, brs, oof_all = [], [], []
    for r in range(reps):
        rs = np.random.default_rng(100 + r); oof = np.zeros(len(y))
        for te in folds(y, k, rs):
            tr = np.setdiff1d(np.arange(len(y)), te)
            oof[te] = make().fit(Xm[tr], y[tr]).predict(Xm[te])
        aucs.append(auc(y, oof)); brs.append(brier(y, oof)); oof_all.append(oof)
    return np.array(aucs), np.array(brs), np.mean(oof_all, axis=0)

small = [feats.index("ejection_fraction"), feats.index("serum_creatinine")]
class Prior:  # always predicts the base rate
    def fit(self, X, y): self.p = y.mean(); return self
    def predict(self, X): return np.full(len(X), self.p)

models = {
    "Base rate only": (lambda: Prior(), X),
    "Logistic, 2 features (EF + creatinine)": (lambda: Logit(1.0), X[:, small]),
    "Logistic, all 11 features": (lambda: Logit(5.0), X),
    "Gradient boosting, all 11 features": (lambda: GBM(), X),
}
rows, oofs = [], {}
for name, (mk, Xm) in models.items():
    a, b, oof = cv(mk, Xm, reps=10 if "Gradient" not in name else 5)
    oofs[name] = oof
    rows.append({"model": name, "auc_mean": a.mean().round(3), "auc_sd_across_repeats": a.std().round(3),
                 "brier_mean": b.mean().round(3), "repeats": len(a)})
res = pd.DataFrame(rows); res.to_csv("data/cv_results.csv", index=False); print(res.to_string())

# bootstrap CI for the AUC of the averaged out-of-fold logistic predictions
p = oofs["Logistic, all 11 features"]; bs = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    if y[i].sum() in (0, len(i)): continue
    bs.append(auc(y[i], p[i]))
print("Logistic all features, bootstrap 95% CI of out-of-fold AUC:", np.percentile(bs, [2.5, 97.5]).round(3))

# coefficients (standardised) on the full data
m = Logit(5.0).fit(X, y)
coef = pd.DataFrame({"feature": feats, "std_coef": m.w[1:].round(3), "odds_ratio_per_sd": np.exp(m.w[1:]).round(2)}).sort_values("std_coef")
coef.to_csv("data/logistic_coefficients.csv", index=False); print(coef.to_string())

# sensitivity: what happens if the leaky 'time' column is included
Xt = np.c_[X, df.time.values]
a, b, _ = cv(lambda: Logit(5.0), Xt)
print("Logistic WITH follow-up time (leaky): AUC", a.mean().round(3))
pd.DataFrame([{"model": "Logistic with follow-up time (leaky, do not use)", "auc_mean": a.mean().round(3)}]).to_csv("data/leakage_check.csv", index=False)

# ---------- figures ----------
fig, ax = plt.subplots(figsize=(7, 4)); r = res.iloc[::-1]
ax.barh(r.model, r.auc_mean, xerr=r.auc_sd_across_repeats, color="#4472c4"); ax.axvline(0.5, color="grey", ls="--")
ax.set_xlim(0.4, 1); ax.set_xlabel("Cross-validated AUC (mean over repeats)"); ax.set_title("Heart failure death, 299 patients")
fig.tight_layout(); fig.savefig("figures/model_auc.png", dpi=150)

fig, ax = plt.subplots(figsize=(5.5, 5)); ax.plot([0, 1], [0, 1], "k--", lw=1)
for name in list(oofs)[1:]:
    q = pd.qcut(pd.Series(oofs[name]).rank(method="first"), 5, labels=False)
    ax.plot([oofs[name][q == k].mean() for k in range(5)], [y[q == k].mean() for k in range(5)], "o-", label=name.replace(", all 11 features", ""))
ax.set_xlabel("Mean predicted risk (fifth of patients)"); ax.set_ylabel("Observed death rate"); ax.legend(fontsize=7, frameon=False)
ax.set_title("Calibration (out-of-fold)"); fig.tight_layout(); fig.savefig("figures/calibration.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 4.5)); ax.barh(coef.feature, coef.std_coef, color=np.where(coef.std_coef > 0, "#c0504d", "#4f81bd"))
ax.set_xlabel("Standardised logistic coefficient (positive = higher death risk)"); fig.tight_layout(); fig.savefig("figures/coefficients.png", dpi=150)
