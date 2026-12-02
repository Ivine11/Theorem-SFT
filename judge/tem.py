import json
import re

path1 = "/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/math500.jsonl"
path2 = "/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/math500/Mistral-7B-Instruct-C_judge8.jsonl"
save_path = path2.replace(".jsonl", "_level.jsonl")
def normalize_text(text: str) -> str:
    """标准化文本用于匹配"""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# 读取第一个数据集（包含 level）
dataset1 = []
with open(path1, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            dataset1.append(json.loads(line))

# 读取第二个数据集（目标数据集）
dataset2 = []
with open(path2, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            dataset2.append(json.loads(line))

# 建立题目 -> level 的映射
problem_to_level = {}
for item in dataset1:
    problem = normalize_text(item.get('problem', ''))
    problem_to_level[problem] = item.get('level')

# 合并 level 到第二个数据集
for item in dataset2:
    question = normalize_text(item.get('question', ''))
    item['level'] = problem_to_level.get(question)

# 保存为 JSONL 文件
with open(save_path, 'w', encoding='utf-8') as f:
    for item in dataset2:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

# 统计
matched = sum(1 for item in dataset2 if item.get('level') is not None)
print(f"总条目: {len(dataset2)}")
print(f"成功匹配level: {matched}")
print(f"未匹配: {len(dataset2) - matched}")