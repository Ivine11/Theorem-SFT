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
import pandas as pd
import matplotlib.pyplot as plt
import re
import time
import json
from PIL import Image
import os
import time

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

model_name_list = ["InternVL3_5-8B" ,"InternVL3-14B","InternVL3_5-8B-A","InternVL3_5-8B-C2"]
model_list = {}





model_list["InternVL3_5-8B"] = "/data/guiyang/xywu/ivine/models/InternVL3_5-8B"
model_list["InternVL3-14B"] = "/data/guiyang/xywu/ivine/models/InternVL3-14B"
model_list["InternVL3_5-8B-A"] = "/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/GEO/InternVL3_5-8B/SFT_A/v0-20260415-212555/checkpoint-5020-merge"
model_list["InternVL3_5-8B-C2"] =  "/data/guiyang/xywu/ivine/others/HowSFT/train/output_dir/GEO/InternVL3_5-8B/SFT_C_stage2/v0-20260415-220858/checkpoint-738-merge"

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
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size),
                 interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def load_image(image_file, input_size=448, max_num=6):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(
        image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
model = AutoModel.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    device_map='auto').eval()

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
generation_config = dict(num_beams=1, max_new_tokens=512, do_sample=False)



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
    
    # extra_instruct = "\nExample output format:<think> Step-by-step reasoning process. </think><answer> your final answer </answer>"
    # if data_name == "geo_invalid":
    #     print("invalid")
    #     extra_instruct = "\nExample output format:<think> Step-by-step reasoning process. </think><answer> your final answer </answer>\nIf you encounter any problems during the reasoning process, you can point them out and stop responding."

    for e in tqdm(data):
        dataset_id = e["id"]
        if dataset_id in have_judged:
            continue 
        image = e["image"]
        question_text = e["question"]
        # question_text += extra_instruct
        image = e["image"]
        image_path = image

        pixel_values = load_image(
            image_path, max_num=6).to(torch.bfloat16).cuda()
        response = model.chat(tokenizer, pixel_values,
                              question_text, generation_config)
        final_assistant_response =response
        # final_answer = re.search(r"<answer>(.*?)</answer>", final_assistant_response, re.DOTALL)
        # e["response"] = {"final_assistant_response":final_assistant_response, "final_answer":final_answer}
        save_e = {"id":dataset_id, "question":e["question"], "answer":e["answer"], "response":{"final_answer": final_assistant_response}}
        # print(save_e)
        with open(save_path, "a") as f:
            json.dump(save_e, f)
            f.write("\n")




names_list = [
    "geo_test",
]
# names_list =["geo_8K"]
for data_name in names_list:
    print(f"process data:{data_name}")
    # data_name = args.data_name
    evalData = EvalDataset(data_name)
    data=evalData.get_data()

    eval_GEO(data, data_name)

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

    