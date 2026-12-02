import pickle, random
with open("data/processed.pkl", "rb") as fh:
    d = pickle.load(fh)
titles = d["titles"]

MATCH = ["vs", "战胜", "击败", "险胜", "大胜", "不敌", "输给", "比分", "篮板",
         "进球", "夺冠", "晋级", "淘汰", "战平", "负于", "VS"]
PROFILE = ["专访", "表示", "坦言", "直言", "赛后", "主帅", "球员", "教练",
           "队长", "外援", "加盟", "转会", "退役"]

def label(t):
    t = t.lower()
    if any(w.lower() in t for w in MATCH):
        return "match"
    if any(w in t for w in PROFILE):
        return "profile"
    return "other"

labels = [label(t) for t in titles]

random.seed(7)
for g in ["match", "profile"]:
    idx = [i for i, l in enumerate(labels) if l == g]
    print(f"\n=== {g} 抽样 (共{len(idx)}条) ===")
    for i in random.sample(idx, min(20, len(idx))):
        print(titles[i])