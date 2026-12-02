import argparse
# 创建解析器
parser = argparse.ArgumentParser(description="Set model number and device.")

# 添加参数
parser.add_argument("--model_number", type=int, default=2, help="Model number (default: 4)")
parser.add_argument("--device", type=str, default="none", help="Device (default: cuda:7)")
parser.add_argument("--data_name", type=str, default="group_invalid", help="Device (default: cuda:7)")

args = parser.parse_args()

import os
# os.environ["http_proxy"] = "http://127.0.0.1:7890"
# os.environ["https_proxy"] = "http://127.0.0.1:7890"
os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.device}"
data_name = args.data_name
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import matplotlib.pyplot as plt
import re
import time
import json
# -------------参数准备
# 测试程序需要设置的内容：task， model， device
# 命名原则 basemodel-task-A/B/C， 【task-A/B/C】 对应于那个任务经过哪个实验训练得到
model_name_list = ["Qwen3-4B-Instruct-2507","Qwen3-4B-math-A","Qwen3-4B-math-C","Qwen3-4B-ugphy-C","Qwen3-4B-ugphy-B"
    ,"Qwen3-4B-ugphy-C1","Qwen3-4B-ugphy-B1","Llama-3.2-3B","Llama-3.2-3B-mathgeo-c1","Llama-3.2-3B-math-c","Llama-3.2-3B-mathgeo-c2"
    ,"Llama-3.2-3B-MATH-A","Llama-3.2-3B-math-c1","Llama-3.2-3B-math-c2","Llama-3.2-3B-math-c3","Llama-3.2-3B-math-B1",
    "MiniCPM4.1-8B","MiniCPM4.1-8B-c1","MiniCPM4.1-8B-A" ,"MiniCPM4.1-8B-C3","Llama-3.2-3B-trivia-A","Mistral-7B-Instruct","Mistral-7B-Instruct-A","Mistral-7B-Instruct-C"]
model_list = {}








model_list["Qwen3-4B-Instruct-2507"] = "/data/guiyang/xywu/ivine/models/Qwen3-4B-Instruct-2507"
model_list["Qwen3-4B-math-A"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Qwen3-4B-Instruct-2507/SFT_A/v0-20260411-163655/checkpoint-717-merge"
model_list["Qwen3-4B-math-C"] ="/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Qwen3-4B-Instruct-2507/SFT_C_stage2/v0-20260411-175001/checkpoint-952-merge"
model_list["Qwen3-4B-ugphy-C"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/sft_qwen3_4b_stage2_mlp/v0-20260410-171411/checkpoint-310-merge"
model_list["Qwen3-4B-ugphy-B"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/sft_qwen3_4b_stage2/v0-20260410-152125/checkpoint-310-merge"
model_list["Qwen3-4B-ugphy-C1"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/sft_qwen3_4b_stage2_mlp/v0-20260410-171411/checkpoint-310-merge"
model_list["Qwen3-4B-ugphy-B1"] =   "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/sft_qwen3_4b_stage1/v5-20260410-104113/checkpoint-2495-merge"
model_list["Llama-3.2-3B"] =  "/data/guiyang/xywu/ivine/models/Llama-3.2-3B-Instruct"
model_list["Llama-3.2-3B-mathgeo-c1"] =  "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/math-geo/Llama-3.2-3B-Instruct/SFT_C_stage1/v0-20260413-194806/checkpoint-428-merge"
model_list["Llama-3.2-3B-math-c"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Llama-3.2-3B-Instruct/SFT_C_stage2/v1-20260413-203628/checkpoint-318-merge"
model_list["Llama-3.2-3B-mathgeo-c2"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/math-geo/Llama-3.2-3B-Instruct/SFT_C_stage2/v0-20260413-220123/checkpoint-2025-merge"
model_list["Llama-3.2-3B-MATH-A"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Llama-3.2-3B-Instruct/SFT_A/v0-20260414-083213/checkpoint-795-merge"
model_list["Llama-3.2-3B-math-c1"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Llama-3.2-3B-Instruct/SFT_C_stage1/v0-20260413-214000/checkpoint-135-merge"
model_list["Llama-3.2-3B-math-c2"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Llama-3.2-3B-Instruct/SFT_C_stage2/v2-20260414-102828/checkpoint-636-merge"
model_list["Llama-3.2-3B-math-c3"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Llama-3.2-3B-Instruct/SFT_C_stage3/v1-20260414-151430/checkpoint-294-merge"
model_list["Llama-3.2-3B-math-B1"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Llama-3.2-3B-Instruct/SFT_B_stage1/v0-20260414-124224/checkpoint-270-merge"
model_list["MiniCPM4.1-8B"] = "/data/guiyang/xywu/ivine/models/MiniCPM4.1-8B"
model_list["MiniCPM4.1-8B-c1"] =  "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/MiniCPM4.1-8B/SFT_C_stage1/v0-20260417-141044/checkpoint-202-merge"
model_list["MiniCPM4.1-8B-A"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/MiniCPM4.1-8B/SFT_A/v0-20260417-140941/checkpoint-1906-merge"
model_list["MiniCPM4.1-8B-C3"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/MiniCPM4.1-8B/SFT_C_stage3/v0-20260419-142806/checkpoint-293-merge"
model_list["Llama-3.2-3B-trivia-A"] = "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/triviaqa/Llama-3.2-3B-Instruct/SFT_A/v1-20260427-113049/checkpoint-4998-merge"
model_list["Mistral-7B-Instruct"] =  "/data/guiyang/xywu/ivine/models/Mistral-7B-Instruct-v0.3"
model_list["Mistral-7B-Instruct-A"] =   "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Mistral-7B-Instruct-v0.3/SFT_A/v1-20260422-184228/checkpoint-717-merge"
model_list["Mistral-7B-Instruct-C"] =  "/data/guiyang/jlei/ruiying/HowSFT/train/output_dir/MATH/Mistral-7B-Instruct-v0.3/SFT_C_stage1/v0-20260422-184244/checkpoint-404-merge"
model_name = model_name_list[args.model_number]
MODEL_PATH = model_list[model_name]
save_root = "/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000" #保存地址
# 运行指令展示：python -m eval.eval_qwen3 --model_number 1 --device 1
# 多卡推理指令展示：python -m eval.eval_qwen3 --model_number 1 --device 1，2,3,4
# ---------------设置完成-------------

print("Loading model and processor...")
# config = AutoConfig.from_pretrained(MODEL_PATH)
# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
    # attn_implementation="flash_attention_2",
    trust_remote_code=True
)
# ----complete model init
print("Model and processor loaded.")


def math_prompt(question):
    return f'''You are a physics and mathematics expert. Solve the problem concisely.

Requirements:
1. Output ONLY the key steps essential to the solution.
2. Cite critical theorems or formulas when used.
3. Skip trivial calculations and obvious explanations.

Problem:
{question}

Output format:
<think>
Key reasoning steps only.
</think><answer>your final answer</answer>'''

class EvalDataset():

    def __init__(self, data_name):
        self.data_name = data_name
        self.mapping = {
            "ugphy": self.ugphy,
            "math500": self.math500,
            "math100": self.math100,
            "ugphy_train": self.ugphy_train,
            "math_train": self.math_train,
            "math_test_all": self.math_test_all,
            "gsm": self.gsm,
            "AgievalSATMath":self.AgievalSATMath,
            "AgievalMath":self.AgievalMath,
            "LiveMath":self.LiveMath,
            "trivia":self.trivia,
            "omni":self.omni,
            "aime2024":self.aime2024,
            "aime2025":self.aime2025,
            "aime2026":self.aime2026,

        }


    def aime2026(self):
        path = "/data/guiyang/xywu/ivine/datasets/Math-Eval/aime2026.parquet"

        # 读取 parquet 文件
        df = pd.read_parquet(path)

        # 转换为列表（整个 DataFrame 转为嵌套列表）
        data_list = df.values.tolist()

        # 或者转换为字典列表（每行是一个字典）
        dict_list = df.to_dict('records')
        for i in range(len(dict_list)):
            dict_list[i]["id"] = dict_list[i].pop("problem_idx")
            dict_list[i]["question"] = dict_list[i].pop("problem")
        return dict_list



    def aime2025(self):
        path = "/data/guiyang/xywu/ivine/datasets/Math-Eval/aime2025.parquet"

        # 读取 parquet 文件
        df = pd.read_parquet(path)

        # 转换为列表（整个 DataFrame 转为嵌套列表）
        data_list = df.values.tolist()

        # 或者转换为字典列表（每行是一个字典）
        dict_list = df.to_dict('records')
        for i in range(len(dict_list)):
            dict_list[i]["question"] = dict_list[i].pop("Problem")
            dict_list[i]["id"] = dict_list[i].pop("ID")
            dict_list[i]["answer"] = dict_list[i].pop("Answer")
        return dict_list



    def aime2024(self):
        path = "/data/guiyang/xywu/ivine/datasets/Math-Eval/aime2024.parquet"

        # 读取 parquet 文件
        df = pd.read_parquet(path)

        # 转换为列表（整个 DataFrame 转为嵌套列表）
        data_list = df.values.tolist()

        # 或者转换为字典列表（每行是一个字典）
        dict_list = df.to_dict('records')
        for i in range(len(dict_list)):
            dict_list[i]["question"] = dict_list[i].pop("problem")
        return dict_list

    def omni(self):
        path = "/data/guiyang/xywu/ivine/datasets/Math-Eval/omni-math.jsonl"
        new_data = []
        with open(path, "r") as f:
            i=0
            for line in f:
                i+=1
                e = json.loads(line)
                e["question"] = e.pop("problem")
                e["id"] = str(i)+"_"+str(e["difficulty"])
                new_data.append(e)
        return new_data
    
    def trivia(self):

        path = "/data/guiyang/xywu/ivine/datasets/triviaqa/test-00000-of-00001-ba0fca6668444755.parquet"

        # 读取 parquet 文件
        df = pd.read_parquet(path)

        # 转换为列表（整个 DataFrame 转为嵌套列表）
        data_list = df.values.tolist()

        # 或者转换为字典列表（每行是一个字典）
        dict_list = df.to_dict('records')
        for i in range(len(dict_list)):
            dict_list[i]["id"] = i
            dict_list[i]["answer"] = list(dict_list[i]["answer"])
        return dict_list


    def LiveMath(self):
        import numpy as np
        path = "/data/guiyang/xywu/ivine/datasets/Math-Eval/livebench-math.parquet"
        
        # 读取 parquet 文件
        df = pd.read_parquet(path)

        # 转换为列表（整个 DataFrame 转为嵌套列表）
        data_list = df.values.tolist()

        # 或者转换为字典列表（每行是一个字典）
        dict_list = df.to_dict('records')
        new_data = []
        i=0
        for item in dict_list:
        # 提取 turns 中的问题（第一个元素）
            if isinstance(item['turns'], np.ndarray):
                question_text = item['turns'][0]
            else:
                question_text = item['turns'][0]
            
            # 提取答案（ground_truth）
            answer_text = item['ground_truth']
            new_item = {}
            new_item["id"] = item["question_id"]
            new_item["question"] = question_text
            new_item["answer"] = answer_text
            new_data.append(new_item)
            i+=1
        return new_data


    def AgievalSATMath(self):
        import re
        path = "/data/guiyang/xywu/ivine/datasets/Math-Eval/agieval-sat-math-test.parquet"
        
        # 读取 parquet 文件
        df = pd.read_parquet(path)

        # 转换为列表（整个 DataFrame 转为嵌套列表）
        data_list = df.values.tolist()

        # 或者转换为字典列表（每行是一个字典）
        dict_list = df.to_dict('records')
        new_data = []
        i=0
        for item in dict_list:
            # 获取原始题目
            base_question = item['query']
            
            # 提取选项文本
            choices = item['choices']
            
            # 将选项列表转成 A. B. C. D. 格式的字符串
            # 假设 choices 顺序就是 A, B, C, D
            options_str = ""
            for idx, choice_text in enumerate(choices):
                letter = chr(65 + idx)  # 65 = 'A'
                # 选项文本里可能已经包含 (A) 等标记，需要清理一下
                # 这里简单提取真正的文本部分（去掉已有的 (A) 等前缀）
                cleaned_choice = re.sub(r'^\([A-D]\)\s*', '', choice_text)  # 去掉 (A) 前缀
                options_str += f"{letter}. {cleaned_choice}\n"
            
            # 合并：原问题 + 选项行
            # 注意原问题结尾可能已经有 "Answer Choices:"，需要适当处理
            # 这里简单在问题末尾加上 "Which of the following is correct?"
            # 更通用的做法：保持原样，直接追加选项行
            if "Answer Choices:" in base_question:
                # 如果原问题已经包含选项行，先截断到选项行之前
                base_question = base_question.split("Answer Choices:")[0].strip()
            
            final_question = f"{base_question}\n\nOptions:\n{options_str}"
            
            # 获取正确答案
            gold_index = item['gold'][0]  # gold 是数组，取第一个
            correct_letter = chr(65 + gold_index)
            
            answer = correct_letter
            new_item = {}
            new_item["id"] = i
            new_item["question"] = final_question
            new_item["answer"] = answer
            new_data.append(new_item)
            i+=1
        return new_data



    def AgievalMath(self):
        path = "/data/guiyang/xywu/ivine/datasets/Math-Eval/agieval-math.parquet"
        
        # 读取 parquet 文件
        df = pd.read_parquet(path)

        # 转换为列表（整个 DataFrame 转为嵌套列表）
        data_list = df.values.tolist()

        # 或者转换为字典列表（每行是一个字典）
        dict_list = df.to_dict('records')
        new_data = []
        i=0
        for e in dict_list:
            e["question"]=e.pop("query")
            e["id"] = i
            i+=1
            new_data.append(e)
        return new_data



    def gsm(self):
        path = "/data/guiyang/xywu/ivine/datasets/gsm8k/main/test-00000-of-00001.parquet"

        # 读取 parquet 文件
        df = pd.read_parquet(path)

        # 转换为列表（整个 DataFrame 转为嵌套列表）
        data_list = df.values.tolist()

        # 或者转换为字典列表（每行是一个字典）
        dict_list = df.to_dict('records')
        new_data = []
        for i in range(len(dict_list)):
            e = dict_list[i]
            e["id"] = i
            new_data.append(e)
        return new_data


# need return id question answer
    def ugphy_train(self):
        path = "/data/guiyang/xywu/ivine/datasets/UGPhysics/train_fixed.jsonl"
        
        new_data = []
        with open(path, "r") as f:
            for line in f:
                e = json.loads(line)
                new_e = e.copy()
                new_e = {"id":e["id"], "question":e["question"], "answer":e["response"]}
                new_data.append(new_e)
        return new_data


    def math_train(self):
        path = "/data/guiyang/xywu/ivine/datasets/MATH/train_A.jsonl"
        
        new_data = []
        with open(path, "r") as f:
            id = 0
            for line in f:
                e = json.loads(line)
                new_e = e.copy()
                new_e = {"id":id, "question":e["question"], "answer":e["response"]}
                new_data.append(new_e)
                id+=1
        return new_data



    def math_test_all(self):
        path = "/data/guiyang/xywu/ivine/datasets/MATH/math_test.jsonl"
        
        new_data = []
        with open(path, "r") as f:
            id = 0
            for line in f:
                e = json.loads(line)
                new_e = e.copy()
                new_e = {"id":id, "question":e["problem"], "answer":e["solution"]}
                new_data.append(new_e)
                id+=1
        return new_data


# need return id question answer
    def math500(self):
        path = "/data/guiyang/xywu/ivine/datasets/MATH/test.jsonl"
        
        new_data = []
        with open(path, "r") as f:
            for line in f:
                e = json.loads(line)
                new_data.append(e)
        return new_data
    

    def math100(self):
        path = "/data/guiyang/xywu/ivine/datasets/MATH/math_test_level5_sample_100.jsonl"
        
        new_data = []
        with open(path, "r") as f:
            for line in f:
                e = json.loads(line)
                new_data.append(e)
        return new_data


    def ugphy(self):
        path = "/data/guiyang/xywu/ivine/datasets/UGPhysics/test.jsonl"
        
        new_data = []
        with open(path, "r") as f:
            for line in f:
                e = json.loads(line)
                new_e = e.copy()
                new_e = {"id":e["index"], "question":e["problem"], "answer":e["answers"]}
                new_data.append(new_e)
        return new_data


    def get_data(self):
        mapping = self.mapping

        if self.data_name not in mapping:
            raise ValueError(f"Unknown dataset: {self.data_name}")

        return mapping[self.data_name]()




from PIL import Image
import re
from tqdm import tqdm

def eval(data, data_name):
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    save_root_data = os.path.join(save_root, data_name)

    # 修正：检查 save_root_data 是否存在
    if not os.path.exists(save_root_data):
        os.makedirs(save_root_data)

    # 修正：应该是 save_root_data 而不是 save_path
    save_path = os.path.join(save_root_data, f"{model_name}.jsonl")
    print(save_path)
    have_judged = []
    if os.path.exists(save_path):
        with open(save_path, "r") as f:
            for line in f:
                e = json.loads(line)
                have_judged.append(e["id"])
    

    for e in tqdm(data):
      
        dataset_id = e["id"]
        if dataset_id in have_judged:
            continue 
  
        question_text = math_prompt(e["question"])
        # question_text += extra_instruct


        messages = [
            {"role": "user", "content": question_text}
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        # Inference: Generation of the output
        outputs = model.generate(
            **model_inputs,
            max_new_tokens=10000,
            return_dict_in_generate=True,
        )
        generated_ids = outputs['sequences']
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        content = tokenizer.decode(output_ids, skip_special_tokens=True)
        # final_answer = re.search(r"<answer>(.*?)</answer>", final_assistant_response, re.DOTALL)
        # e["response"] = {"final_assistant_response":final_assistant_response, "final_answer":final_answer}
        save_e = {"id":dataset_id, "answer":e["answer"], "response":{"final_answer": content}, "question":e["question"]}
        # print(save_e)
        with open(save_path, "a") as f:
            json.dump(save_e, f)
            f.write("\n")



names_list = [
    # "math500",
    "AgievalSATMath",
    # "AgievalMath",
    # "LiveMath",
    # # "trivia",
    #  "omni"
    # "gsm"

]

for data_name in names_list:
    print(f"process data:{data_name}")
  
    evalData = EvalDataset(data_name)
    data=evalData.get_data()

    eval(data, data_name)

# data_name = args.data_name
# evalData = EvalDataset(data_name)
# data=evalData.get_data()

# eval(data, data_name)

    