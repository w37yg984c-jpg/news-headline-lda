import os, re, pickle
import jieba
from gensim.corpora import Dictionary

ROOT = "sports"
STOP = set(open("data/stopwords.txt", encoding="utf-8").read().split())

def clean(text):
    text = re.sub(r"<.*?>|http\S+", "", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text):
    text = clean(text)
    return [w for w in jieba.lcut(text) if w.strip() and w not in STOP and len(w) > 1]

titles, articles = [], []
for f in os.listdir(ROOT):
    if not f.endswith(".txt"):
        continue
    with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
        lines = [l for l in fh.read().splitlines() if l.strip()]
    if len(lines) < 2:
        continue
    titles.append(lines[0].strip())
    articles.append(" ".join(lines[1:]))

print("有效文档数:", len(titles))

art_tokens = [tokenize(a) for a in articles]
title_tokens = [tokenize(t) for t in titles]

# 只用正文建词典（教授核心要求）
dictionary = Dictionary(art_tokens)
dictionary.filter_extremes(no_below=5, no_above=0.5)

art_bow = [dictionary.doc2bow(t) for t in art_tokens]
title_bow = [dictionary.doc2bow(t) for t in title_tokens]

# 标题 OOV 比例
oov, total = 0, 0
for t in title_tokens:
    for w in t:
        total += 1
        if w not in dictionary.token2id:
            oov += 1
print(f"标题 OOV 比例: {oov/total:.3f}")

with open("data/processed.pkl", "wb") as fh:
    pickle.dump({
        "titles": titles, "articles": articles,
        "art_bow": art_bow, "title_bow": title_bow,
        "dictionary": dictionary,
    }, fh)

print("已保存 data/processed.pkl")
print("词典大小:", len(dictionary))