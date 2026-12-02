import pickle, re, random
import numpy as np
from gensim.models import LdaModel, CoherenceModel

with open("data/processed.pkl", "rb") as fh:
    d = pickle.load(fh)
dictionary = d["dictionary"]
titles, art_bow = d["titles"], d["art_bow"]

MATCH = ["vs", "战胜", "击败", "险胜", "大胜", "不敌", "输给", "比分", "篮板",
         "进球", "夺冠", "晋级", "淘汰", "战平", "负于", "VS"]
PROFILE = ["专访", "表示", "坦言", "直言", "赛后", "主帅", "球员", "教练",
           "队长", "外援", "加盟", "转会", "退役"]

def label(title):
    t = title.lower()
    if any(w.lower() in t for w in MATCH):
        return "match"
    if any(w in t for w in PROFILE):
        return "profile"
    return "other"

labels = [label(t) for t in titles]
from collections import Counter
print("分组分布:", Counter(labels))

# 选 K（u_mass，沿用之前）
print("K\tcoherence")
best_k, best_c = None, -float("inf")
for k in range(4, 13):
    m = LdaModel(art_bow, num_topics=k, id2word=dictionary,
                 random_state=42, passes=5, iterations=100)
    c = CoherenceModel(model=m, corpus=art_bow, dictionary=dictionary,
                       coherence="u_mass").get_coherence()
    print(f"{k}\t{c:.4f}")
    if c > best_c:
        best_c, best_k = c, k
print("选定 K =", best_k)

# 最终模型（加强训练，稳定性更好）
lda = LdaModel(art_bow, num_topics=best_k, id2word=dictionary,
               random_state=42, passes=30, iterations=400,
               alpha="auto", eta="auto")

def doc_vec(bow):
    v = np.zeros(best_k)
    for i, p in lda[bow]:
        v[i] = p
    return v

# 每组主题均值
groups = {"match": [], "profile": []}
for lab, bow in zip(labels, art_bow):
    if lab in groups:
        groups[lab].append(doc_vec(bow))

for g, vecs in groups.items():
    arr = np.array(vecs)
    print(f"\n{g}  n={len(arr)}")
    print("主题均值:", np.round(arr.mean(axis=0), 3))

# 主题-词：看每个主题是什么
print("\n主题-词 top8:")
for i in range(best_k):
    words = [w for w, _ in lda.show_topic(i, topn=8)]
    print(f"T{i}: {' '.join(words)}")

with open("data/lda_group_results.pkl", "wb") as fh:
    pickle.dump({"K": best_k, "labels": labels, "lda": lda}, fh)
print("\n已保存 data/lda_group_results.pkl")