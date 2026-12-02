import argparse
# 创建解析器
parser = argparse.ArgumentParser(description="Set model number and device.")

# 添加参数
parser.add_argument("--model_number", type=int, default=2, help="Model number (default: 4)")
parser.add_argument("--device", type=str, default=1, help="Device (default: cuda:7)")
parser.add_argument("--data_name", type=str, default="group_invalid", help="Device (default: cuda:7)")

args = parser.parse_args()

import os
# os.environ["http_proxy"] = "http://127.0.0.1:7890"
# os.environ["https_proxy"] = "http://127.0.0.1:7890"
os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.device}"
data_name = args.data_name
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, AutoConfig,Qwen3VLForConditionalGeneration
# from .utils import run_evaluation
import pandas as pd
import matplotlib.pyplot as plt
import re
import time
import json
model_name_list = ["Qwen2.5-VL-7B", "geo_theorem","geo_theorem_mlp","geo_7B_A","geo_text_mlp_image","geo_theorem_mlp_v2",
"GeoqaText326","GeoqaImage326","geo_7B_B2","geo_7B_C2","Qwen2.5-VL-3B","geo_3B_c2","geo_theorem_mlp_v14","geo_theorem_v7",
"geo_theorem_mlp_3B_v15","geo_3B_A_wo_it","geo_3B_B2","geo_3B_B1","geo_3B_B2_wo_it","ThinkLite-VL-7B","MM-Eureka-Qwen-7B",
"Vision-R1-7B","Qwen2.5-VL-72B","Qwen2.5-VL-7B-MathV-C1","Qwen2.5-VL-7B-MathV-C2","Qwen3-VL-8B","Qwen3-VL-8B-A","Qwen3-VL-8B-B","Qwen3-VL-8B-C","Qwen3-VL-30B","Qwen3-VL-30B-C"]
model_list = {}
model_list["Qwen2.5-VL-7B"] = "/data/guiyang/xywu/ivine/models/Qwen2.5-VL-7B-Instruct"
model_list["geo_theorem"] = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem/v1-20260407-105620/checkpoint-1195-merge" #纯文本全调
model_list["geo_theorem_mlp"] = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem_mlp/v0-20260407-105825/checkpoint-1195-merge" #纯文本调mlp
model_list["geo_7B_A"] = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_geo_cot_image/v1-20260407-144410/checkpoint-2510-merge" #image all
model_list["geo_text_mlp_image"] = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_geo_cot_image/v1-20260407-144410/checkpoint-2510-merge" #firt mlp text, second: image all
model_list["geo_theorem_mlp_v2"] = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem_mlp/v2-20260408-111223/checkpoint-2510-merge" #firt mlp text, second: image all
model_list["GeoqaText326"] = "/data/guiyang/xywu/ivine/models/checkpoints/geoqa-text-checkpoint-180-merge"
model_list["GeoqaImage326"] = "/data/guiyang/xywu/ivine/models/checkpoints/geoqa-imagecheckpoint-180-merge"
model_list["geo_7B_B2"]  = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem/v6-20260408-164220/checkpoint-739-merge" #8
model_list["geo_7B_C2"]  = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem_mlp/v7-20260408-175006/checkpoint-739-merge" #9
model_list["Qwen2.5-VL-3B"] = "/data/guiyang/xywu/ivine/models/Qwen2.5-VL-3B-Instruct" #10
model_list["geo_3B_c2"] = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem_mlp/v9-20260409-100838/checkpoint-3695-merge"#11
model_list["geo_theorem_mlp_v14"]  = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem_mlp/v14-20260409-161109/checkpoint-739-merge"#12
model_list["geo_theorem_v7"]  =  "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem/v7-20260409-161251/checkpoint-739-merge"#13
model_list["geo_theorem_mlp_3B_v15"]  =  "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem_mlp/v15-20260409-180344/checkpoint-3695-merge" #14
model_list["geo_3B_A_wo_it"]  = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_geo_cot_image_3B_A/v0-20260414-171010/checkpoint-2510-merge"
model_list["geo_3B_B2"]  =  "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem_3B/v1-20260415-111916/checkpoint-1478-merge"
model_list["geo_3B_B1"]  =  "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_learn_geo_theorem_3B/v0-20260410-181636_stage1/checkpoint-478-merge"
model_list["geo_3B_B2_wo_it"]  = "/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/GEO/Qwen2.5-VL-3B-Instruct/SFT_B_stage2/v1-20260416-114524/checkpoint-369-merge"
model_list["ThinkLite-VL-7B"]  =  "/data/guiyang/xywu/ivine/models/ThinkLite-VL-7B"
model_list["MM-Eureka-Qwen-7B"]  =  "/data/guiyang/xywu/ivine/models/MM-Eureka-Qwen-7B"
model_list["Vision-R1-7B"]  = "/data/guiyang/xywu/ivine/models/Vision-R1-7B"
model_list["Qwen2.5-VL-72B"] = "/data/guiyang/xywu/ivine/models/Qwen2.5-VL-7B-Instruct"
model_list["Qwen2.5-VL-7B-MathV-C1"] = "/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/Math-V/Qwen2.5-VL-7B-Instruct/SFT_C_stage1/v0-20260419-203731/checkpoint-370-merge"
model_list["Qwen2.5-VL-7B-MathV-C2"] = "/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/Math-V/Qwen2.5-VL-7B-Instruct/SFT_C_stage2/v0-20260419-215201/checkpoint-3564-merge"
model_list["Qwen3-VL-8B"] = "/data/guiyang/xywu/ivine/models/Qwen3-VL-8B-Instruct"
model_list["Qwen3-VL-8B-A"] = "/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/GEO/Qwen3-VL-8B-Instruct/SFT_A/v4-20260420-202315/checkpoint-2007-merge"
model_list["Qwen3-VL-8B-B"] = "/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/GEO/Qwen3-VL-8B-Instruct/SFT_B_stage2/v2-20260421-160502/checkpoint-369-merge"
model_list["Qwen3-VL-8B-C"] = "/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/GEO/Qwen3-VL-8B-Instruct/SFT_C_stage2/v1-20260421-091353/checkpoint-246-merge"
model_list["Qwen3-VL-30B"] = "/data/guiyang/xywu/ivine/models/Qwen3-VL-30B-A3B-Instruct"
model_list["Qwen3-VL-30B-C"] = "/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/GEO/Qwen3-VL-30B-A3B-Instruct/SFT_C_stage1/v0-20260422-220640/checkpoint-240-merge"
# model_list["GeoqaImageCheck7B"] = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_geoqa_iamge_learn_check/v0-20260331-110907/checkpoint-120-merge"
# model_list["GeoqaImageCheck3B"] = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_geoqa_iamge_learn_check_3B/v0-20260331-111508/checkpoint-120-merge"
# model_list["CodeTextLocal2"]  = "/data/guiyang/xywu/ivine/others/Thyme/output_dir/sft_text_only/v6-20260327-134725/checkpoint-647-merge"
# model_name_list = ["Qwen2.5-VL-3B", "Qwen2.5-VL-7B", "Qwen2.5-VL-72B"]
# model_list = {}
# model_list["Qwen2.5-VL-3B"] = "/data/guiyang/xywu/ivine/models/Qwen2.5-VL-3B-Instruct"
# model_list["Qwen2.5-VL-7B"] = "/data/guiyang/xywu/ivine/models/Qwen2.5-VL-7B-Instruct"
# model_list["Qwen2.5-VL-72B"] = "/data/guiyang/xywu/ivine/models/Qwen2.5-VL-72B-Instruct"
# model_list[""] = ""
model_name = model_name_list[args.model_number]
MODEL_PATH = model_list[model_name]



class EvalDataset():

    def __init__(self, data_name):
        self.data_name = data_name
        self.mapping = {
            "HallusionBench": self.HallusionBench,
            "RH_halu": self.RH_halu,
            "RH_reason": self.RH_reason,
            "mmbench":self.mmbench,
            "haloquest":self.haloquest,
            "mmstar":self.mmstar,
            "MathVistaMini":self.MathVistaMini,
            "POPE":self.POPE,
            "amber":self.amber,
            "mmhal":self.mmhal,
            "geo_invalid":self.geo_invalid,
            "geo_group":self.geo_group,
            "geo_value_group":self.geo_value_group,
            "geo_name_group":self.geo_name_group,
            "geo_test":self.geo_test,
            "MathVisionMini":self.MathVisionMini,
            "MathVerseMini":self.MathVerseMini,
        }
# 每条数据需要提供 image， question， answer, id
# Hallusion Bench

    # def geo_8k(self):
    #     data_path = "/data/guiyang/xywu/ivine/datasets/GEOQA_R1V_Train_8K_zip/jsonl/train_cot_train_local.jsonl"
    #     # data_cnt = 3000
    #     new_data = []
    #     e = None
    #     with open(data_path, "r") as f:
    #         for line in f:
    #             e = json.loads(line)
    #             # print(e)
    #             e["image"] = e['images'][0]
    #             question = e["question"] 
    #             if '<image>' in question:
    #                 question = question.replace('<image>','')
    #             e["question"] = question
    #             e["answer"] = e["solution"]
    #             new_e = e
    #             # if len(e["image"]) > 1:
    #             #     continue
    #             new_data.append(new_e)
    #             # data_cnt -= 1
    #             # if data_cnt < 1:
    #             #     break
    #     # print(e)
    #     return new_data





    def geo_test(self):
        data_path = "/data/guiyang/xywu/ivine/datasets/geoqa_test/geoqa_test_data.jsonl"
        # data_cnt = 3000
        new_data = []
        e = None
        with open(data_path, "r") as f:
            for line in f:
                e = json.loads(line)
                # print(e)
                e["image"] = e['images'][0]
                question = e["question"] 
                if '<image>' in question:
                    question = question.replace('<image>','')
                e["question"] = question
                new_e = e
                # if len(e["image"]) > 1:
                #     continue
                new_data.append(new_e)
                # data_cnt -= 1
                # if data_cnt < 1:
                #     break
        # print(e)
        return new_data

    def geo_invalid(self):
        data_path = "/data/guiyang/xywu/ivine/datasets/GEOQA_8K/jsonl/GeoQA_8K_invalid_check_local_root.jsonl"
        # data_cnt = 3000
        new_data = []
        with open(data_path, "r") as f:
            for line in f:
                e = json.loads(line)
                e["image"] = e.pop("image")
                e["question"] = e.pop("modified_question")
                e["answer"] = e.pop("response")
                new_e = e
                # if len(e["image"]) > 1:
                #     continue
                new_data.append(new_e)
                # data_cnt -= 1
                # if data_cnt < 1:
                #     break
        return new_data
    
    def geo_group(self):
        data_path = "/data/guiyang/xywu/ivine/datasets/GEOQA_8K/jsonl/GeoQA_8K_group_check_6_local_root.jsonl"
        # data_cnt = 3000
        new_data = []
        with open(data_path, "r") as f:
            for line in f:
                e = json.loads(line)
                new_e = e
                # if len(e["image"]) > 1:
                #     continue

                new_e["image"] = new_e.pop("image")
                new_e["answer"] = new_e.pop("response") #原来的response 但是按理已经无效了
                new_e["ori_answer"] = new_e.pop("ori_response")
                new_data.append(new_e)
                # data_cnt -= 1
                # if data_cnt < 1:
                #     break
        return new_data


    def geo_value_group(self):
        data_path = "/data/guiyang/xywu/ivine/datasets/geoqa_test/geoqa_test_data_value_group.jsonl"
        # data_cnt = 3000
        new_data = []
        e = None
        with open(data_path, "r") as f:
            for line in f:
                e = json.loads(line)
                new_e = e
                # if len(e["image"]) > 1:
                #     continue
                # print(new_e)
                question = new_e["question"]
                question.replace("<image>", "")
                new_e["question"] = question
                new_e["image"] = new_e["images"][0]
                if "response" in new_e.keys():
                    new_e["answer"] = new_e.pop("response") #原来的response 但是按理已经无效了
                # new_e["ori_answer"] = new_e.pop("ori_response")
                new_data.append(new_e)
                # data_cnt -= 1
                # if data_cnt < 1:
                #     break
        return new_data


    def geo_name_group(self):
        data_path = "/data/guiyang/xywu/ivine/datasets/geoqa_test/geoqa_test_data_name_group.jsonl"
        # data_cnt = 3000
        new_data = []
        with open(data_path, "r") as f:
            for line in f:
                e = json.loads(line)
                new_e = e
                # if len(e["image"]) > 1:
                #     continue
                question = new_e["question"]
                question.replace("<image>", "")
                new_e["question"] = question
                new_e["image"] = new_e["images"][0]
                if "response" in new_e.keys():
                    new_e["answer"] = new_e.pop("response") #原来的response 但是按理已经无效了
                # new_e["ori_answer"] = new_e.pop("ori_response")
                new_data.append(new_e)
                # data_cnt -= 1
                # if data_cnt < 1:
                #     break
        return new_data


    def mmhal(self):
        path = "/data/guiyang/xywu/ivine/datasets/MMHal-Bench/data/train-00000-of-00001.parquet"
            # 1. 加载 Parquet → DataFrame
        df = pd.read_parquet(path)
        # image_root = "/data/guiyang/xywu/ivine/datasets/MMHal-Bench/images"
        # 2. 转成 list[dict]
        records = df.to_dict(orient="records")      
        data = []
        i = 0
        for e in records:
            # print(e
            e["id"] = i
            i+=1
            # e["type"] = e['question_type']
            # e["image"] = os.path.join(image_root, e['path'])
            e["answer"] = e["gt_answer"]
            data.append(e)
        return data
        
    def HallusionBench(self):
        path = "/data/guiyang/xywu/ivine/datasets/HallusionBench/data/image-00000-of-00001_with_index.parquet"
        # 1. 加载 Parquet → DataFrame
        df = pd.read_parquet(path)

        # 2. 转成 list[dict]
        records = df.to_dict(orient="records")
        data = []
        for e in records:
            e["id"] = e.pop("index")
            e["answer"] = e.pop("gt_answer_details")
            # e["type"] = e["category"]+"_"+e["subcategory"]
            data.append(e)
        return data
    

    def RH_halu(self):
        image_root = "/data/guiyang/xywu/ivine/datasets/RH-Bench"
        data_path = f"/data/guiyang/xywu/ivine/datasets/RH-Bench/halu_data.json"
        ds = json.load(open(data_path, "r"))
        data = []
        image_root = "/data/guiyang/xywu/ivine/datasets/RH-Bench"
        for e in ds:
            # e["type"] = e.pop("question_type")
            e["image"] = os.path.join(image_root, e["image"])
            data.append(e)
        return data


    def RH_reason(self):
        image_root = "/data/guiyang/xywu/ivine/datasets/RH-Bench"
        data_path = f"/data/guiyang/xywu/ivine/datasets/RH-Bench/reason_data.json"
        ds = json.load(open(data_path, "r"))
        data = []
        image_root = "/data/guiyang/xywu/ivine/datasets/RH-Bench"
        for e in ds:
            # e["type"] = e.pop("question_type")
            e["image"] = os.path.join(image_root, e["image"])
            data.append(e)
        return data
    

    def mmbench(self):
        text_qa_path = "/data/guiyang/xywu/ivine/datasets/MMBench_EN/data/dev-00000-of-00001-75b6649fb044d38b.parquet"
            # 1. 加载 Parquet → DataFrame
        df = pd.read_parquet(text_qa_path)

        # 2. 转成 list[dict]
        records = df.to_dict(orient="records")
        data = []
        for e in records:
            e["id"] = e.pop("index")
            hint = e["hint"]
            query = e["question"]
            e["question"]= f"Hint:{hint}Question{query}\nOptions:A.{e['A']}\nB.{e['B']}\nC.{e['C']}\nD.{e['D']}"
            # e["type"] = e.pop("category")
            data.append(e)
        return data

    def haloquest(self):
        data_path = "/data/guiyang/xywu/ivine/datasets/haloquest/haloquest-eval.json"
        image_file = "/data/guiyang/xywu/ivine/datasets/haloquest/images"
        ds = []
        with open(data_path, "r") as f:
            ds = json.load(f)
        data = []
        for e in ds:
            image_name = e["image_name"]
            e["image"] = os.path.join(image_file, image_name)
            if not os.path.exists(e["image"]):
                continue
            # 只测试
            if e["image"]==None:
                i+=1
                pbar.update(1)
                continue
            e["answer"] = e["groundtruth responses"]
            # e["type"] = e["hallucination type"]
            data.append(e)
        return data

    def mmstar(self):
        path = "/data/guiyang/xywu/ivine/datasets/MMStar/mmstar.parquet"

            # 1. 加载 Parquet → DataFrame
        df = pd.read_parquet(path)

        # 2. 转成 list[dict]
        records = df.to_dict(orient="records")
        data = []
        for e in records:
            e["id"] = e.pop("index")
            # e["type"] = e["category"]+"_"+e["l2_category"]
            data.append(e)
        return data
# 增加数据集POPE CHAIR ，在写prompt的时候要写 cot和非cot的
    def MathVistaMini(self):
        path = "/data/guiyang/xywu/ivine/datasets/MathVista/data/testmini-00000-of-00001-725687bf7a18d64b.parquet"
            # 1. 加载 Parquet → DataFrame
        df = pd.read_parquet(path)

        # 2. 转成 list[dict]
        records = df.to_dict(orient="records")      
        data = []
        extra_instruct = "\nExample output format:<think> Step-by-step reasoning process. </think><answer> your final answer </answer>"
        image = None
        for e in records:
            # print(e)
            e["id"] = e.pop("pid")
            e["image"] = e["decoded_image"]
            e["question"] = e["query"] + extra_instruct
            # e["type"] = e['metadata']["task"]
            image = e["image"]
            data.append(e)
        # print(image)
        return data

# 增加数据集POPE CHAIR ，在写prompt的时候要写 cot和非cot的
    def MathVisionMini(self):
        path =  "/data/guiyang/xywu/ivine/datasets/MathVision/data/testmini-00000-of-00001-f8ff70fcb2f29b1d.parquet"
            # 1. 加载 Parquet → DataFrame
        df = pd.read_parquet(path)

        # 2. 转成 list[dict]
        records = df.to_dict(orient="records")      
        data = []
        extra_instruct = "\nExample output format:<think> Step-by-step reasoning process. </think><answer> your final answer </answer>"
        image = None
        for e in records:
            # print(e)
            e["image"] = e["decoded_image"]
            e["question"] = e["question"] + extra_instruct
            # e["type"] = e['metadata']["task"]
            image = e["image"]
            data.append(e)
        # print(image)
        return data



    def MathVerseMini(self):
        path =  "/data/guiyang/xywu/ivine/datasets/MathVerse/testmini.parquet"
            # 1. 加载 Parquet → DataFrame
        df = pd.read_parquet(path)

        # 2. 转成 list[dict]
        records = df.to_dict(orient="records")      
        data = []
        extra_instruct = "\nExample output format:<think> Step-by-step reasoning process. </think><answer> your final answer </answer>"
        image = None
        for e in records:
            # print(e)
            e["id"] = e["sample_index"] + "_" + e["problem_index"]
            e["question"] = e["question"] + extra_instruct
            # e["type"] = e['metadata']["task"]
            data.append(e)
        # print(image)
        return data


    def POPE(self):
        # 获取文件夹路径
        folder_path = "/data/guiyang/xywu/ivine/datasets/POPE"
        
        # 获取文件夹中所有 .parquet 文件的路径
        parquet_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.parquet')]
        
        # 读取每个 .parquet 文件并拼接为一个 DataFrame
        df_list = []
        for file in parquet_files:
            df = pd.read_parquet(file)
            df_list.append(df)
        
        # 拼接所有 DataFrame
        combined_df = pd.concat(df_list, ignore_index=True)
        
        # 转成 list[dict]
        records = combined_df.to_dict(orient="records")
        data = []
        for e in records:
            # e["type"] = e['category']
            data.append(e)
        
        return data

    def amber(self):
        # 获取文件夹路径
        folder_path = "/data/guiyang/xywu/ivine/datasets/amber/discriminative"
        
        # 获取文件夹中所有 .parquet 文件的路径
        parquet_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.parquet')]
        
        # 读取每个 .parquet 文件并拼接为一个 DataFrame
        df_list = []
        for file in parquet_files:
            df = pd.read_parquet(file)
            df_list.append(df)
        
        # 拼接所有 DataFrame
        combined_df = pd.concat(df_list, ignore_index=True)
        
        # 转成 list[dict]
        records = combined_df.to_dict(orient="records")
        data = []
        for e in records:
            # e["type"] = e['category']
            e["question"] = e["query"]
            e["answer"] = e["truth"]
            data.append(e)
        
        return data

    def get_data(self):
        mapping = self.mapping

        if self.data_name not in mapping:
            raise ValueError(f"Unknown dataset: {self.data_name}")

        return mapping[self.data_name]()




import json

def load_visual_probe():
    val_path = "/data/pengruiying/data/model_scope/datasets/Antoinette/VisualProbe_Hard/val.json"
    val_data = json.load(open(val_path, "r"))
    image_root = "/data/pengruiying/data/model_scope/datasets/Antoinette"
    new_data = []
    for e in val_data:
        new_e = {}
        new_e["image"] = os.path.join(image_root, e["images"][0])
        new_e["question"] = e["problem"].replace("<image>", "")
        new_e["answer"] = e["solution"]
        new_data.append(new_e)
    return new_data


def load_Thyme_RL():
    data_path = "/data/pengruiying/data/model_scope/datasets/Kwai-Keye/Thyme-RL/jsonl/train.jsonl"
    data_cnt = 3000
    new_data = []
    with open(data_path, "r") as f:
        for line in f:
            e = json.loads(line)
            new_e = {}
            if len(e["images"]) > 1:
                continue
            new_e["image"] = e["images"][0]
            new_e["question"] = e["question"]
            new_e["answer"] = e["solution"]
            new_data.append(new_e)
            data_cnt -= 1
            if data_cnt < 1:
                break
    return new_data


def load_GEOQA_test():
    data_path = "/data/pengruiying/data/model_scope/datasets/AI-ModelScope/GEOQA_R1V_Train_8K/jsonl/GQA_test.jsonl"
    data_cnt = 3000
    new_data = []
    with open(data_path, "r") as f:
        for line in f:
            e = json.loads(line)
            new_e = {}
            if len(e["image"]) > 1:
                continue
            new_e["image_path"] = e["image"][0]
            new_e["question"] = e["question"]
            new_e["answer"] = e["response"]
            new_data.append(new_e)
            data_cnt -= 1
            if data_cnt < 1:
                break
    return new_data


import base64
import tempfile
import cv2
import numpy as np

def process_image_input(image_input):
    """
    处理多种格式的图片输入，返回图片路径（可能是临时文件）
    注意：如果返回的是临时文件路径，调用者需要在使用后删除
    """
    temp_file_created = False
    image_path = None
    
    try:
        # 1. 如果是字符串且文件存在，直接返回路径
        if isinstance(image_input, str) and os.path.exists(image_input):
            return image_input, False
        
        # 2. 创建临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            # 2.1 bytes 类型
            if isinstance(image_input, bytes):
                tmp_file.write(image_input)
            # 2.2 PIL Image 类型
            elif isinstance(image_input, Image.Image):
                image_input.save(tmp_file, format='JPEG')
            # 2.3 文件对象（如 BytesIO）
            elif hasattr(image_input, 'read'):
                tmp_file.write(image_input.read())
            # 2.4 base64 字符串
            elif isinstance(image_input, str):
                import base64
                try:
                    image_data = base64.b64decode(image_input)
                    tmp_file.write(image_data)
                except:
                    raise ValueError("Invalid base64 string")
            # 2.5 其他类型，尝试转换
            # 2.4 字典类型
            elif isinstance(image_input, dict):
                # 尝试从常见的键中获取图片数据
                image_data = None
                
                # 常见的图片数据键名
                possible_keys = ['bytes', 'image', 'data', 'content', 'img', 'picture', 'bytes_data']
                
                for key in possible_keys:
                    if key in image_input:
                        image_data = image_input[key]
                        break
                
                # 如果没找到，尝试获取第一个值
                if image_data is None and len(image_input) > 0:
                    image_data = list(image_input.values())[0]
                    print(f"Warning: Using first value from dict as image data")
                
                if image_data is None:
                    raise ValueError("No image data found in dictionary")
                
                # 递归处理获取到的数据
                if isinstance(image_data, bytes):
                    tmp_file.write(image_data)
                elif isinstance(image_data, str):
                    # 可能是 base64 字符串
                    import base64
                    try:
                        # 去除可能的前缀 (如 "data:image/jpeg;base64,")
                        if ',' in image_data and image_data.startswith('data:'):
                            image_data = image_data.split(',', 1)[1]
                        tmp_file.write(base64.b64decode(image_data))
                    except:
                        # 如果不是 base64，当作普通字符串（不太可能）
                        tmp_file.write(image_data.encode('utf-8'))
                        
            else:
                try:
                    tmp_file.write(bytes(image_input))
                except:
                    raise ValueError(f"Unsupported image type: {type(image_input)}")
            
            image_path = tmp_file.name
            temp_file_created = True
        
        return image_path, temp_file_created
        
    except Exception as e:
        if temp_file_created and image_path and os.path.exists(image_path):
            try:
                os.unlink(image_path)
            except:
                pass
        raise e



def base64_to_tempfile(base64_str):
    if ',' in base64_str:
        base64_str = base64_str.split(',')[1]
    img_bytes = base64.b64decode(base64_str)
    # 将 bytes 转 numpy
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)

    # 写临时文件
    temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(temp_file.name, img)
    return temp_file.name  # 返回路径，process_vision_info 可以直接读


# 在保存到 JSON 之前，确保所有数据都是 JSON 可序列化的
def convert_to_serializable(obj):
    """递归转换 bytes 为字符串"""
    if isinstance(obj, bytes):
        return obj.decode('utf-8', errors='ignore')
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_serializable(item) for item in obj)
    else:
        return obj


def eval(data, data_name):
    # data = load_Thyme_RL()
    # save_path = "/data/pengruiying/code/Thyme/result/Thyme_RL.jsonl"
    save_root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_3_30"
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
        image = e["image"]
        question_text = e["question"]
        
        # 处理图片输入
        if isinstance(image, str) and os.path.exists(image):
            # image 是文件路径
            print("Generating model output...")
            final_assistant_response, final_answer = run_evaluation(
                question_text, image, model, processor
            )
        else:
            # image 是其他格式（bytes, PIL Image等）
            image_path = None
            is_temp = False
            try:
                image_path, is_temp = process_image_input(image)
                
                print("Generating model output...")
                final_assistant_response, final_answer = run_evaluation(
                    question_text, image_path, model, processor
                )
                
            except Exception as e:
                print(f"Error: {e}")
                continue
            finally:
                # 只有在创建了临时文件时才删除
                if is_temp and image_path and os.path.exists(image_path):
                    try:
                        os.unlink(image_path)
                    except Exception as e:
                        print(f"Error deleting temp file: {e}")
        
        # 转换 bytes 为字符串
        final_assistant_response = convert_to_serializable(final_assistant_response)
        final_answer = convert_to_serializable(final_answer)
        e["response"] = {
            "final_assistant_response": final_assistant_response, 
            "final_answer": final_answer
        }
        save_e =e
        # print(e)
        with open(save_path, "a") as f:
            json.dump(save_e, f)
            f.write("\n")

from PIL import Image
import re
from tqdm import tqdm

def eval_GEO(data, data_name):
    save_root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7"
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
        image = e["image"]
        question_text = e["question"]

        image = e["image"]
        image_path = image
        is_temp = False

        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question_text}
            ],
        }]
        # image = Image.open(image_path)
        if isinstance(image_path, dict) and "bytes" in image_path:  
            # 如果是 bytes，需要转成 PIL.Image
            from PIL import Image
            from io import BytesIO
            image = Image.open(BytesIO(image_path["bytes"])).convert("RGB")
           
            
        elif type(image_path) is bytes:
            from PIL import Image
            from io import BytesIO
            
            image = Image.open(BytesIO(image_path)).convert("RGB")
        else:
        
            from PIL import Image
            image = Image.open(image_path).convert("RGB")

        # 构造 prompt
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # tokenizer + image
        inputs = processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt"
        )

        inputs = inputs.to(model.device)
        # 推理
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=5000
        )

        # 只保留新生成token
        generated_ids = generated_ids[:, inputs.input_ids.shape[-1]:]

        # 解码
        generated_text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )
        # 只有在创建了临时文件时才删除
        if is_temp and image_path and os.path.exists(image_path):
            try:
                os.unlink(image_path)
            except Exception as e:
                print(f"Error deleting temp file: {e}")
        final_assistant_response = generated_text[0]
        # final_answer = re.search(r"<answer>(.*?)</answer>", final_assistant_response, re.DOTALL)
        # e["response"] = {"final_assistant_response":final_assistant_response, "final_answer":final_answer}
        save_e = {"id":dataset_id, "question":e["question"], "answer":e["answer"], "response":{"final_answer": generated_text[0]}}
        # print(save_e)
        with open(save_path, "a") as f:
            json.dump(save_e, f)
            f.write("\n")


def eval_GEO_batch(data, data_name, batch_size=8):
    save_root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_3_30"
    save_root_data = os.path.join(save_root, data_name)
    
    if not os.path.exists(save_root_data):
        os.makedirs(save_root_data)
    
    save_path = os.path.join(save_root_data, f"{model_name}.jsonl")
    print(save_path)
    
    # 读取已处理的数据
    have_judged = set()
    if os.path.exists(save_path):
        with open(save_path, "r") as f:
            for line in f:
                e = json.loads(line)
                have_judged.add(e["id"])
    
    # extra_instruct = "\nExample output format:<think> Step-by-step reasoning process. </think><answer> your final answer </answer>"
    # if data_name == "geo_invalid":
    #     print("invalid")
    #     extra_instruct = "\nExample output format:<think> Step-by-step reasoning process. </think><answer> your final answer </answer>\nIf you encounter any problems during the reasoning process, you can point them out and stop responding."
    
    # 过滤未处理的数据
    pending_data = [e for e in data if e["id"] not in have_judged]
    
    # 批量处理
    for i in tqdm(range(0, len(pending_data), batch_size)):
        batch = pending_data[i:i+batch_size]
        
        # 准备批量数据
        batch_images = []
        batch_texts = []
        batch_ids = []
        
        for e in batch:
            image_path = e["image"]
            if not os.path.exists(image_path):
                continue
            
            # question_text = e["question"] + extra_instruct
            batch_images.append(Image.open(image_path))
            batch_texts.append(question_text)
            batch_ids.append(e["id"])
        
        if not batch_images:
            continue
        
        # 批量构建消息
        batch_messages = []
        for text in batch_texts:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": text}
                ],
            }]
            batch_messages.append(messages)
        
        # 批量处理
        texts = [processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        ) for messages in batch_messages]
        
        # 批量编码
        inputs = processor(
            text=texts,
            images=batch_images,
            padding=True,
            return_tensors="pt"
        )
        
        inputs = inputs.to(model.device)
        
        # 批量生成
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=1024,
            )
        
        # 解码
        generated_ids = generated_ids[:, inputs.input_ids.shape[-1]:]
        generated_texts = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )
        
        # 保存结果
        for e, generated_text in zip(batch, generated_texts):
            e["response"] = {"final_answer": generated_text}
            with open(save_path, "a") as f:
                json.dump(e, f)
                f.write("\n")
        
        # 清理图像内存
        for img in batch_images:
            img.close()

# names_list = [
#     "geo_test",
# ]
# # names_list =["geo_8K"]
# for data_name in names_list:
#     print(f"process data:{data_name}")
#     # data_name = args.data_name
#     evalData = EvalDataset(data_name)
#     data=evalData.get_data()

#     eval_GEO(data, data_name)

# eval_GEO()
# eval("thyme_rl")
# --- 3. Prepare Input Data (Example) ---
# Example question and responses (replace with your actual data)
# Example case (sampled from MME-RealWorld-Lite bench)
# question_text = ("Question: What is the plate number of the blue car in the picture?\nOptions:\n"
#                  "A. S OT 911\n"
#                  "B. S TQ 119\n"
#                  "C. S QT 911\n"
#                  "D. B QT 119\n"
#                  "E. This image doesn't feature the plate number.\n"
#                  "Please select the correct answer from the options above.")
# image_path = "eval/17127.jpg"

data_name = args.data_name
evalData = EvalDataset(data_name)
data=evalData.get_data()


print("Loading model and processor...")
config = AutoConfig.from_pretrained(MODEL_PATH)
# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     MODEL_PATH,
#     torch_dtype=torch.bfloat16,
#     device_map="auto", # Automatically distributes model across available GPUs
#     attn_implementation="sdpa",
#     config=config
# )

if "/Qwen3-VL" in MODEL_PATH:

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto", # Automatically distributes model across available GPUs
        attn_implementation="sdpa",
        config=config
    )
else:
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto", # Automatically distributes model across available GPUs
        attn_implementation="sdpa",
        config=config
    )

processor = AutoProcessor.from_pretrained(MODEL_PATH)
# ----complete model init
print("Model and processor loaded.")




eval_GEO(data, data_name)   