# 体育新闻中的赛事与人物叙事：基于 LDA 主题模型的量化分析

## 研究问题
本研究旨在探讨体育新闻报道中，以“赛事战报”为主和以“人物特写”为主的文本在主题分布上是否存在系统性差异，并量化这种差异。

## 数据来源
本研究使用清华大学 THUCNews 数据集（体育类）。原始数据包含 1,654 篇体育新闻文本（UTF-8 编码）。每个文件第一行为标题，其余为正文。

## 文件结构
- `sports/`: 存放 1,654 篇原始新闻 `.txt` 文件。
- `data/stopwords.txt`: 中文停用词表。
- `data/processed.pkl`: 预处理后生成的分词及 BoW（词袋）数据（由脚本自动生成）。
- `01_preprocess.py`: 数据清洗、jieba 分词、构建词典并保存处理结果的脚本。
- `02_train_lda.py`: 训练单 LDA 模型，并按标题关键词对新闻进行自动分组的脚本。
- `03_analysis.py`: 计算两组主题均值，进行 Mann-Whitney U 检验，并生成对比图的脚本。
- `output/`: 存放运行生成的图表（如 `results_group_means.png`）。
- `report.pdf`: 最终提交的中文报告。

## 如何重现结果
请确保已安装 `jieba`, `gensim`, `scipy`, `matplotlib` 等依赖。在终端中依次运行：

```bash
# 1. 预处理数据（生成 data/processed.pkl）
python 01_preprocess.py

# 2. 训练 LDA 模型并分组（生成 data/lda_group_results.pkl）
python 02_train_lda.py

# 3. 分析结果与画图（输出统计表并生成 output/results_group_means.png）
python 03_analysis.py# news-headline-lda
