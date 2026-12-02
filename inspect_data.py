import os, random

ROOT = "sports"
files = [f for f in os.listdir(ROOT) if f.endswith(".txt")]
print("文件总数:", len(files))

random.seed(42)
for f in random.sample(files, 3):
    with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    print("=" * 40)
    print("文件名:", f)
    print("行数:", len(lines))
    print("标题:", lines[0] if lines else "(空)")
    print("正文首行:", lines[1][:60] if len(lines) > 1 else "(无)")