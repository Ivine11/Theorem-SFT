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
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/LiveMath"
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/gsm"
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/AgievalSATMath"
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/gsm"
# root="/home/ma-user/work/ivine/DRIL_neurips/HowSFT/result/4_13_max_token10000/LiveMath"
# root = "/data/guiyang/xywu/ivine/others/Thyme/eval/eval_results_4_7/geo_value_group"
path_name_list = os.listdir(root)
path_list = [os.path.join(root, e) for e in path_name_list if "judge8" in e
             ]
for data_path in path_list:
    all_s = 0
    right_s = 0
    right_s2 = 0
    with open(data_path, "r") as f:
        for line in f:
            e = json.loads(line)
            all_s +=1
            if e["judge"]:
                right_s+=1
            # if all_s >280:
            #     if e["judge"]:
                    # right_s2+=1
            if all_s > 1500 :
                break
    print(data_path)
    a = [right_s, all_s, right_s/all_s]
    print(a)