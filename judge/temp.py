import pandas as pd

path =  "/data/guiyang/xywu/ivine/datasets/Math-Eval/agieval-math.parquet"

# 读取 parquet 文件
df = pd.read_parquet(path)

# 转换为列表（整个 DataFrame 转为嵌套列表）
data_list = df.values.tolist()

# 或者转换为字典列表（每行是一个字典）
dict_list = df.to_dict('records')
print(len(dict_list))
print(dict_list[0])