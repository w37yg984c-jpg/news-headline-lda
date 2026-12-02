import pickle
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("data/lda_group_results.pkl", "rb") as fh:
    r = pickle.load(fh)
lda, labels, K = r["lda"], r["labels"], r["K"]

with open("data/processed.pkl", "rb") as fh:
    d = pickle.load(fh)
art_bow = d["art_bow"]

def doc_vec(bow):
    v = np.zeros(K)
    for i, p in lda[bow]:
        v[i] = p
    return v

groups = {"match": [], "profile": []}
for lab, bow in zip(labels, art_bow):
    if lab in groups:
        groups[lab].append(doc_vec(bow))

# 每个主题做 Mann-Whitney U 检验
print("主题\tmatch均值\tprofile均值\tp值")
for i in range(K):
    a = np.array([v[i] for v in groups["match"]])
    b = np.array([v[i] for v in groups["profile"]])
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    print(f"T{i}\t{a.mean():.3f}\t\t{b.mean():.3f}\t\t{p:.4f}")

# 画分组主题均值条形图
means_match = np.mean(groups["match"], axis=0)
means_profile = np.mean(groups["profile"], axis=0)
x = np.arange(K)
w = 0.35
plt.bar(x - w/2, means_match, w, label="Match report")
plt.bar(x + w/2, means_profile, w, label="Profile feature")
plt.xticks(x, [f"T{i}" for i in range(K)])
plt.ylabel("Mean topic probability")
plt.legend()
plt.tight_layout()
plt.savefig("results_group_means.png", dpi=150)
print("图已重新生成")