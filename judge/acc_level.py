import json
data_path = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/geo_value_group"
import os
root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/geo_test"
root = "/data/guiyang/xywu/ivine/others/HowSFT/result/qwen3/ugphy"
root="/data/guiyang/xywu/ivine/others/HowSFT/result/qwen3/math100"
root = "/data/guiyang/xywu/ivine/others/HowSFT/result/4_13_max_token10000/math500"
root="/data/guiyang/xywu/ivine/others/HowSFT/result/qwen3/math500"
root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/MathVisionMini"
root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/math500"
root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/LiveMath"
root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/AgievalSATMath"
root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/AgievalMath"
root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/omni"
root = "/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/omni"
root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/math500"
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/LiveMath"
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/gsm"
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/AgievalSATMath"
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/gsm"
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/LiveMath"
# root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/geo_value_group"
path_name_list = os.listdir(root)
path_list = [os.path.join(root, e) for e in path_name_list if "judge8_level" in e
             ]
for data_path in path_list:
    all_s = 0
    right_s = 0
    # 按 level 统计
    level_stats = {}  # {level: {"all": 0, "right": 0}}
    
    with open(data_path, "r") as f:
        for line in f:
            e = json.loads(line)
            level = e.get("level")  # 获取 level 字段
            
            all_s += 1
            if e["judge"]:
                right_s += 1
            
            # 按 level 统计
            if level is not None:
                if level not in level_stats:
                    level_stats[level] = {"all": 0, "right": 0}
                level_stats[level]["all"] += 1
                if e["judge"]:
                    level_stats[level]["right"] += 1
    
    print(f"\n{'='*50}")
    print(data_path)
    print(f"总体: 正确={right_s}, 总数={all_s}, 准确率={right_s/all_s:.4f}")
    print(f"\n按难度级别统计:")
    print(f"{'Level':<8} {'正确':<8} {'总数':<8} {'准确率':<10}")
    print("-" * 40)
    for level in sorted(level_stats.keys()):
        stats = level_stats[level]
        acc = stats["right"] / stats["all"] if stats["all"] > 0 else 0
        print(f"{level:<8} {stats['right']:<8} {stats['all']:<8} {acc:.4f}")