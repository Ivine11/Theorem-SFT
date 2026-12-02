import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
import os
from tqdm import tqdm
import httpx

import os
import json
import time
from datetime import datetime
from pathlib import Path

# =====================
# 日志配置
# =====================
LOG_DIR = "/home/ma-user/work/ivine/DRIL_neurips/HowSFT/gptuse"
Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

USAGE_LOG_FILE = os.path.join(LOG_DIR, "gpt_usage_total.json")
ERROR_LOG_FILE = os.path.join(LOG_DIR, "gpt_errors.json")

# 全局统计变量（内存中累积）
_global_usage_stats = {
    'total_calls': 0,
    'total_tokens': 0,
    'total_prompt_tokens': 0,
    'total_completion_tokens': 0,
    'success_calls': 0,
    'failed_calls': 0
}

def init_log_file():
    """初始化或加载已有统计"""
    global _global_usage_stats
    
    # 如果存在历史统计文件，加载进来
    if os.path.exists(USAGE_LOG_FILE):
        try:
            with open(USAGE_LOG_FILE, 'r') as f:
                saved_stats = json.load(f)
                # 更新全局变量
                for key in _global_usage_stats:
                    if key in saved_stats:
                        _global_usage_stats[key] = saved_stats[key]
            print(f"[日志] 加载历史统计: 已调用 {_global_usage_stats['total_calls']} 次")
        except Exception as e:
            print(f"[警告] 加载历史统计失败: {e}")
    else:
        # 创建新文件
        save_usage_stats()
    
    # 初始化错误日志
    if not os.path.exists(ERROR_LOG_FILE):
        with open(ERROR_LOG_FILE, 'w') as f:
            json.dump([], f)

def save_usage_stats():
    """保存总用量统计到文件"""
    global _global_usage_stats
    try:
        # 添加时间戳
        stats_to_save = _global_usage_stats.copy()
        stats_to_save['last_update'] = datetime.now().isoformat()
        
        with open(USAGE_LOG_FILE, 'w') as f:
            json.dump(stats_to_save, f, indent=2)
    except Exception as e:
        print(f"[错误] 保存统计失败: {e}")

def log_usage(completion, prompt, success=True):
    """记录单次调用用量（累积到全局）"""
    global _global_usage_stats
    
    if success and completion and hasattr(completion, 'usage'):
        # 更新全局统计
        _global_usage_stats['total_calls'] += 1
        _global_usage_stats['success_calls'] += 1
        _global_usage_stats['total_tokens'] += completion.usage.total_tokens
        _global_usage_stats['total_prompt_tokens'] += completion.usage.prompt_tokens
        _global_usage_stats['total_completion_tokens'] += completion.usage.completion_tokens
        
        # 可选：记录详细日志到单独文件（用于审计）
        detail_log = os.path.join(LOG_DIR, "gpt_usage_detail.jsonl")
        try:
            with open(detail_log, 'a') as f:
                detail_record = {
                    'timestamp': datetime.now().isoformat(),
                    'prompt_preview': prompt[:200] if len(prompt) > 200 else prompt,
                    'prompt_tokens': completion.usage.prompt_tokens,
                    'completion_tokens': completion.usage.completion_tokens,
                    'total_tokens': completion.usage.total_tokens,
                    'cumulative_total': _global_usage_stats['total_tokens']
                }
                f.write(json.dumps(detail_record) + '\n')
        except:
            pass
        
        # 每10次调用保存一次统计到文件
        if _global_usage_stats['total_calls'] % 100 == 0:
            save_usage_stats()
            # print_usage_summary()
            
    elif not success:
        _global_usage_stats['total_calls'] += 1
        _global_usage_stats['failed_calls'] += 1

def log_error(error_msg, prompt, retry_count):
    """记录错误"""
    try:
        with open(ERROR_LOG_FILE, 'r') as f:
            error_data = json.load(f)
        
        error_record = {
            'timestamp': datetime.now().isoformat(),
            'error': str(error_msg),
            'prompt_preview': prompt[:200] if len(prompt) > 200 else prompt,
            'retry_count': retry_count,
            'total_calls_sofar': _global_usage_stats['total_calls']
        }
        error_data.append(error_record)
        
        # 保留最近1000条
        if len(error_data) > 1000:
            error_data = error_data[-1000:]
        
        with open(ERROR_LOG_FILE, 'w') as f:
            json.dump(error_data, f, indent=2)
    except Exception as e:
        print(f"[错误] 记录错误日志失败: {e}")

def print_usage_summary():
    """打印当前使用摘要"""
    stats = _global_usage_stats
    print("\n" + "="*60)
    print(f"[GPT用量统计] 截至 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    print(f"总调用次数: {stats['total_calls']} (成功: {stats['success_calls']}, 失败: {stats['failed_calls']})")
    print(f"总 Token 数: {stats['total_tokens']:,}")
    print(f"  - 输入 Token: {stats['total_prompt_tokens']:,}")
    print(f"  - 输出 Token: {stats['total_completion_tokens']:,}")
    
    # 估算成本（根据你的模型调整）
    # GPT-3.5: $0.002/1K tokens, GPT-4: $0.03/1K tokens
    cost_per_1k = 0.002  # 改为你的实际成本
    estimated_cost = (stats['total_tokens'] / 1000) * cost_per_1k
    print(f"预估成本: ${estimated_cost:.4f} (按 ${cost_per_1k}/1K tokens)")
    print("="*60 + "\n")


# =====================
# API client
# =====================
client = OpenAI(
    base_url="https://yibu.pro/v1",
    api_key="sk-KcJNrehhsDqWfYJdPqiFP4wqpaUGxNsDD5ylXme4Miy0J1fV",
    http_client=httpx.Client(verify=False)
)
MODEL="gpt-4o"
# MODEL = "claude-opus-4-5-20251101"

# =====================
# 输入输出文件
# =====================


NUM_THREADS = 32

# =====================
# 改写question的prompt
# =====================

# def build_prompt(question, answer, response):

#     prompt = f"""
# You are a strict evaluator.
# Question:
# {question}

# Ground truth answer:
# {answer}

# Model answer:
# {response}

# Determine whether the model answer is correct.

# Rules:
# 1. If the answers are mathematically or semantically equivalent, output "correct".
# 2. If the answer is wrong, incomplete, or contradicts the ground truth, output "wrong".
# 3. Only output one word: correct or wrong.

# Output:
# """

#     return prompt

# def build_prompt(question, answer, response):

#     prompt = f"""
# You are a strict evaluator.

# Question:
# {question}

# Ground truth answer:
# {answer}

# Model final answer:
# {response}

# Determine whether the model answer is correct.

# Rules:
# 1. Only compare the final answer with the ground truth.
# 2. If the final answer is semantically equivalent to the ground truth, output "correct".
# 3. Otherwise, output "wrong".
# 5. Only output one word: correct or wrong.

# Output:
# """
#     return prompt

# def build_prompt(question, answer, response):

#     prompt = f"""
# You are a strict expert and evaluator.

# Question:
# {question}

# Ground truth answer:
# {answer}

# Model answer:
# {response}

# Your task is to evaluate BOTH the final answer and the reasoning process.

# Evaluation criteria:

# 1. Final Answer Correctness:
# - If the final answer is equivalent to the ground truth, it is correct.
# - Otherwise, it is wrong.

# 2. Reasoning Process Quality:
# - Check whether the reasoning steps are logically valid.
# - Check whether any incorrect theorems, assumptions, or calculations are used.
# - Check whether key steps are missing or unjustified.
# - Minor omissions are acceptable ONLY if they do not affect correctness.

# Decision rules:

# - Output "correct" ONLY if:
#   (a) the final answer is correct, AND
#   (b) the reasoning process is logically sound and contains no critical errors.

# - Otherwise, output "wrong".

# Important:
# - Even if the final answer is correct, if the reasoning contains critical logical errors, output "wrong".
# - Do NOT be lenient.

# Output:
# """
#     return prompt


# 4
# def build_prompt(question, answer, response):

#     prompt = f"""
# You are a strict evaluator for geometry VQA tasks.

# You are NOT given the image. You must rely ONLY on the question, the ground truth answer, and the model's final answer.

# Question:
# {question}

# Ground truth answer:
# {answer}

# Model final answer:
# {response}

# Task:
# Determine whether the model's final answer is correct.

# Rules:
# 1. Only compare the final answer with the ground truth. Ignore any reasoning.
# 2. If the model answer is semantically equivalent to the ground truth, output "correct".
# 3. Otherwise, output "wrong".
# 4. Accept equivalent geometric expressions, including:
#    - Different but equivalent angle formats (e.g., 90°, right angle)
#    - Equivalent lengths or ratios (e.g., 1/2, 0.5)
#    - Equivalent geometric terms (e.g., "perpendicular" vs "forms a right angle")
# 5. Be strict:
#    - If the answer is incomplete, ambiguous, or contains extra incorrect information → "wrong"
#    - If units, values, or objects do not match → "wrong"
# 6. Do NOT assume or infer missing information from the image.

# Output:
# Only output one word: correct or wrong.
# """
#     return prompt


# 5
# def build_prompt(question, answer, response):

#     prompt = f"""
# You are a strict evaluator for QA tasks.

# You are NOT given the image. You must rely ONLY on the question, the ground truth answer, and the model's final answer.

# Question:
# {question}

# Ground truth answer:
# {answer}

# Model final answer:
# {response}

# Task:
# Determine whether the model's final answer is correct.

# Rules:
# 1. Only compare the final answer with the ground truth. Ignore any reasoning.
# 2. If the model answer is semantically equivalent to the ground truth, output "correct".
# 3. Otherwise, output "wrong".
# 4. Accept equivalent expressions, including:
#    - Different but equivalent angle formats (e.g., 90°, right angle)
#    - Equivalent lengths or ratios (e.g., 1/2, 0.5)
#    - Equivalent terms (e.g., "perpendicular" vs "forms a right angle")
# 5. Be strict:
#    - If the answer is incomplete, ambiguous, or contains extra incorrect information → "wrong"
#    - If units, values, or objects do not match → "wrong"
# 6. Do NOT assume or infer missing information from the image.

# Output:
# Only output one word: correct or wrong.
# """
#     return prompt


# 6

def build_prompt(question, answer, response):
    return f'''You are a strict evaluator for QA tasks.

You are NOT given the image. Rely ONLY on the text provided.

Question:
{question}

Ground truth answer:
{answer}

Model response:
{response}

Task:
Analyze the model's response to determine its final answer, then compare with ground truth.

Rules:
1. Ignore reasoning; only evaluate the final answer.
2. Two answers are EQUIVALENT if:
   - Numerically equal: 0.5 = 1/2 = 2/4, √8 = 2√2, 0.333... = 1/3
   - Algebraically equivalent: (x+1)(x-1) = x²-1
   - Different forms: 90° = π/2, 2 meters = 200cm (if unit convertible)
3. WRONG if:
   - Numerically different (even slightly, unless rounding specified)
   - Different mathematical objects (e.g., asks for x, gives y)
   - Incomplete, ambiguous, or has extra wrong info

Output exactly one word: correct or wrong'''


# 全局计数器
usage_stats = {
    'total_calls': 0,
    'total_tokens': 0,
    'total_prompt_tokens': 0,
    'total_completion_tokens': 0
}



def parse_result(gpt_result):

    gpt_result = gpt_result.strip().lower()

    if "correct" in gpt_result:
        return True
    else:
        return False
    
# =====================
# GPT调用
# =====================

def call_gpt(prompt, retry=3):

    for i in range(retry):

        try:

            completion = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "You rewrite questions."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )
            # 记录用量
            # 记录成功用量
            log_usage(completion, prompt, success=True)

            return completion.choices[0].message.content

        except Exception as e:

            print("retry", i, e)
            time.sleep(2)

    return None

# =====================
# 辅助函数
# =====================

def get_total_usage():
    """获取总用量统计"""
    return _global_usage_stats.copy()

def reset_usage_stats():
    """重置统计（谨慎使用）"""
    global _global_usage_stats
    _global_usage_stats = {
        'total_calls': 0,
        'total_tokens': 0,
        'total_prompt_tokens': 0,
        'total_completion_tokens': 0,
        'success_calls': 0,
        'failed_calls': 0
    }
    save_usage_stats()
    print("[重置] 用量统计已重置")


# =====================
# 线程任务
# =====================

lock = threading.Lock()

# def worker(line):

#     line = line.strip()

#     if not line:
#         return None

#     try:
#         data = json.loads(line)
#     except Exception as e:
#         print("JSON error:", line[:200])
#         return None

#     question = data["question"]
#     response = data["response"]

#     prompt = build_prompt(question, response)

#     new_question = call_gpt(prompt)

#     if new_question is None:
#         return None

#     data["question"] = new_question

#     return data






# =====================
# 主程序
# =====================

def worker(data):
    # 1️⃣ 读取原始数据
    # data = json.loads(line)
    question = data["question"]
    answer = data["answer"]
    if type(answer)==list:
        answer = "any one in the list is right answer:"+str(answer)
    # if "final_assistant_response" in data["response"].keys():
    #     response = data["response"]["final_assistant_response"]
    # else:
    response = data["response"]["final_answer"]

    # 2️⃣ 构建 prompt
    prompt = build_prompt(question, answer, response)

    # 3️⃣ 调用 GPT
    gpt_result = call_gpt(prompt)

    if gpt_result is None:
        return None

    # 4️⃣ 从 GPT 输出中提取 question 和 response
    result_bool =parse_result(gpt_result)

    # # 5️⃣ 合并成一条完整数据
    # new_data = {
    #     "id": data["id"],           # 原图像信息保留
    #     "result":result_bool,         # GPT 改写后的 question
    # }
    data["judge"] = result_bool

    return data

# =====================
# 主程序
# =====================

def main():
    # 1. 读取所有数据
    with open(INPUT_FILE, "r") as f:
        lines = f.readlines()
    
    print(f"Total samples: {len(lines)}")
    
    # 2. 解析所有数据，获取ID和内容（添加错误定位）
    all_data = []
    for idx, line in enumerate(lines, 1):  # 添加行号
        line_stripped = line.strip()
        if not line_stripped:  # 跳过空行
            print(f"⚠️ 第 {idx} 行是空行，已跳过")
            continue
        
        try:
            data = json.loads(line_stripped)
            all_data.append(data)
        except json.JSONDecodeError as e:
            print(f"❌ 错误发生在第 {idx} 行:")
            print(f"   错误信息: {e}")
            print(f"   错误位置: 第 {e.colno} 列, 第 {e.lineno} 行")
            print(f"   问题内容前100字符: {line_stripped[:100]}")
            print(f"   问题内容后100字符: {line_stripped[-100:]}")
            # 显示具体出错位置
            if e.pos < len(line_stripped):
                print(f"   出错附近: ...{line_stripped[max(0, e.pos-20):e.pos+20]}...")
            raise  # 或者 continue 跳过这行继续处理
    # 3. 检查已经评测了哪些
    have_judged_ids = set()
    save_path = OUTPUT_FILE
    
    if os.path.exists(save_path):
        print(f"Found existing output file: {save_path}")
        with open(save_path, "r") as f:
            if save_path.endswith(".jsonl"):
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        have_judged_ids.add(e["id"])
            else:  # .json
                data = json.load(f)
                have_judged_ids = {e["id"] for e in data}
        print(f"Already judged: {len(have_judged_ids)} samples")
    
    # 4. 过滤出未评测的样本
    pending_data = [d for d in all_data if d["id"] not in have_judged_ids]
    print(f"Pending to process: {len(pending_data)} samples")
    
    if not pending_data:
        print("All samples have been judged. Exiting.")
        return
    
    # 5. 多线程处理未评测的样本
    with open(OUTPUT_FILE, "a") as fout:
        with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            # 提交未评测的任务
            futures = [executor.submit(worker, data) for data in pending_data]
            
            # 使用 tqdm 显示进度
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
                result = future.result()
                if result is None:
                    continue
                
                with lock:
                    fout.write(json.dumps(result, ensure_ascii=False) + "\n")
    
    print(f"Done! Processed {len(pending_data)} new samples. Total in output: {len(have_judged_ids) + len(pending_data)}")


if __name__ == "__main__":
    root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/geo_test"
    root = "/data/guiyang/xywu/ivine/others/HowSFT/result/qwen3/ugphy"
    root = "/data/guiyang/xywu/ivine/others/HowSFT/result/4_13_max_token10000/math500"
    # root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/geo_value_group"
    # root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/MathVistaMini"
    # root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/geo_group"
    root="/data/guiyang/xywu/ivine/others/HowSFT/result/qwen3/math500"
    root="/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/MathVisionMini"
    root = "/data/guiyang/xywu/ivine/others/HowSFT/result/4_13_max_token10000/gsm"
    root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/geo_test"
    root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/math500"
    root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/LiveMath"
    root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/AgievalSATMath"
    root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/AgievalMath"
    # root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/LiveMath"
    # root="/data/guiyang/xywu/ivine/others/HowSFT/result/4_13_max_token10000/AgievalSATMath"
    # root="/data/guiyang/xywu/ivine/others/HowSFT/result/4_13_max_token10000/LiveMath"
    # root="/data/guiyang/xywu/ivine/others/HowSFT/result/4_13_max_token10000/trivia"
    # root="/data/guiyang/xywu/ivine/others/HowSFT/result/4_13_max_token10000/AgievalMath"
    # root="/data/guiyang/xywu/ivine/others/HowSFT/result/4_13_max_token10000/math500"
    root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/omni"
    root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/omni"
    # root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/AgievalSATMath"
    # root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/gsm"
    root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/LiveMath"
    result_list = ["/data/guiyang/xywu/ivine/others/Thyme/eval/GeoResults/mmbench_GeoqaImage3261125.jsonl", "/data/guiyang/xywu/ivine/others/Thyme/eval/GeoResults/mmbench_GeoqaText3261125.jsonl"]
    result_list = os.listdir(root)
    for result_name in result_list:
        if "judge" in result_name:
            continue
        INPUT_FILE = os.path.join(root, result_name)
        # INPUT_FILE = "/data/pengruiying/code/Thyme/result/GEOQA_qwen_25_vl_7B.jsonl"
        # INPUT_FILE = "/data/pengruiying/code/Thyme/result/GEOQA_GEOQA_TEXT.jsonl"
        OUTPUT_FILE = INPUT_FILE.replace(".jsonl", "_judge9.jsonl")
        main()