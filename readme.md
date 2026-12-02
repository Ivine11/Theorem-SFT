# Theorem-SFT

### Memorize Theorems, Not Instances: Probing SFT Generalization through Mathematical Reasoning

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-blue)](https://openreview.net/pdf/e884b8ad1739b35664db39cef96b6a3b76f6ba5a.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2605.09270-b31b1b.svg)](https://arxiv.org/abs/2605.09270)
[![Qwen2.5-VL Model](https://img.shields.io/badge/Hugging%20Face-Qwen2.5--VL-yellow)](https://huggingface.co/Ivine111/Theorem-SFT-VL-7B)
[![Llama Model](https://img.shields.io/badge/Hugging%20Face-Llama-yellow)](https://huggingface.co/Ivine111/Llama-Theorem-SFT-3B)
[![Dataset](https://img.shields.io/badge/Data-Theorem%20Learning-green)](train_data/theorem_data.jsonl)

**Accepted at NeurIPS 2026.**

**Ruiying Peng, Mengyu Yang, Jing Lei, Xiaohui Li, Xueyu Wu, Xinlei Chen**

Theorem-SFT redirects supervised fine-tuning from memorizing problem-solution patterns toward learning reusable mathematical rules: **when a theorem applies, how its variables map to entities, and how its conclusions follow**.

This repository provides training and evaluation code, a generated theorem-learning dataset, and access to our released Qwen2.5-VL and Llama models.

## Resources

| Resource | Link |
| --- | --- |
| Paper | [arXiv](https://arxiv.org/abs/2605.09270) / [PDF](https://arxiv.org/pdf/2605.09270) |
| Released model (Qwen2.5-VL) | [Ivine111/Theorem-SFT-VL-7B](https://huggingface.co/Ivine111/Theorem-SFT-VL-7B) |
| Released model (Llama) | [Ivine111/Llama-Theorem-SFT-3B](https://huggingface.co/Ivine111/Llama-Theorem-SFT-3B) |
| Generated dataset | [theorem_data.jsonl](train_data/theorem_data.jsonl) |
| Training scripts | [LLM](scripts/LLM/) / [Vision-language models](scripts/MLLM/) |
| Evaluation code | [eval/](eval/) / [judge/](judge/) |

## Overview

Standard SFT can reinforce surface correlations in worked solutions instead of the rules needed for generalization. Our analysis identifies two recurring reasoning errors:

- **Premise oversight:** applying a theorem even when its required conditions do not hold.
- **Conclusion misassignment to entities:** selecting a relevant theorem but binding its variables or conclusions to the wrong objects.

Theorem-SFT addresses these errors through structured theorem supervision:

1. **Theorem learning:** de-instantiate mathematical knowledge into explicit conditions, entity-role mappings, and execution logic, supported by examples and counterexamples.
2. **Chain-of-theorems learning:** compose individual rules into deductive sequences, making dependencies between reasoning steps explicit.

The central principle is simple: **memorize theorems, not instances**.

### Highlights

- **Generalizable mathematical reasoning:** theorem supervision improves performance on MATH-500 and transfers to other mathematical benchmarks.
- **Text-to-vision transfer:** text-only theorem supervision improves visual-spatial reasoning on GeoQA without modality-specific retraining.
- **MLP-only adaptation:** adapting MLP layers achieves performance comparable to all-layer adaptation, suggesting a key role for feed-forward components in encoding reasoning rules.

## Selected Results

The following results are reported in the [paper](https://arxiv.org/pdf/2605.09270). Scores are accuracy (%); gains are absolute percentage-point improvements over the corresponding base model.

| Benchmark | Base model | Base | Theorem-SFT: T-All | Theorem-SFT: T-MLP | Best gain |
| --- | --- | ---: | ---: | ---: | ---: |
| MATH-500 | LLaMA-3.2-3B-Instruct | 30.60 | 39.40 | 38.00 | +8.80 |
| GeoQA | Qwen2.5-VL-7B-Instruct | 49.46 | 66.89 | 69.73 | +20.27 |
| GeoQA | Gemma-3-4B-IT | 23.24 | 35.72 | 36.72 | +13.48 |

**T-All** applies theorem supervision with LoRA adaptation across all layers; **T-MLP** restricts adaptation to MLP layers. These are paper-level comparisons across training variants, rather than a separate evaluation of the Hugging Face checkpoint.

## Released Models

| Model | Base model | Format |
| --- | --- | --- |
| [Theorem-SFT-VL-7B](https://huggingface.co/Ivine111/Theorem-SFT-VL-7B) | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Merged BF16 Safetensors |
| [Llama-Theorem-SFT-3B](https://huggingface.co/Ivine111/Llama-Theorem-SFT-3B) | [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Merged checkpoint |

The released checkpoints can be loaded directly with Hugging Face Transformers; no separate LoRA adapter is required. See the [Llama model card](https://huggingface.co/Ivine111/Llama-Theorem-SFT-3B#usage) for its inference example.

### Quick Start

Install the inference dependencies in a CUDA-enabled Python environment:

```bash
pip install torch "transformers>=4.57.1,<5" accelerate pillow
```

The following example performs text-only inference with the released Qwen2.5-VL model:

```python
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

model_id = "Ivine111/Theorem-SFT-VL-7B"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
).eval()
processor = AutoProcessor.from_pretrained(model_id)

messages = [
    {"role": "system", "content": "You are a mathematics expert."},
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": (
                    "A triangle has side lengths 3, 4, and 5. "
                    "Determine whether it is a right triangle. "
                    "State the relevant theorem, its conditions, "
                    "and how its variables map to the given sides."
                ),
            }
        ],
    },
]

text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = processor(text=[text], return_tensors="pt").to(model.device)

with torch.inference_mode():
    output_ids = model.generate(
        **inputs, max_new_tokens=512, do_sample=False
    )

generated_ids = output_ids[:, inputs.input_ids.shape[1]:]
print(
    processor.batch_decode(
        generated_ids, skip_special_tokens=True
    )[0]
)
```

For image-text inference, use the same checkpoint with the [Qwen2.5-VL multimodal inference workflow](https://huggingface.co/docs/transformers/model_doc/qwen2_5_vl).

## Generated Theorem-Learning Dataset

We release [train_data/theorem_data.jsonl](train_data/theorem_data.jsonl), containing **6,456 text-only training records** in JSON Lines format.

[train_data/train_A.jsonl](train_data/train_A.jsonl) is the downloaded MATH training set, separate from our generated theorem-learning dataset.

Each record contains:

| Field | Description |
| --- | --- |
| `theorem` | Name of the mathematical theorem, definition, or rule. |
| `question` | Instruction requesting an analysis of the theorem. |
| `response` | Generated supervision describing the rule, its conditions, and reasoning, with examples and counterexamples. |

For example, the first record concerns **Complementary Angles**. Its response explains the definition and sum constraint, illustrates valid angle pairs, and gives a counterexample where the sum is not 90 degrees.

The released file is the **stage-one theorem-learning dataset**. Its `question` and `response` fields serve as the training input and target; `theorem` provides descriptive metadata. It can be loaded directly by [ms-swift](https://github.com/modelscope/ms-swift), which recognizes the question-response format.

## Training

Training uses [ms-swift](https://github.com/modelscope/ms-swift) and LoRA. Use a Linux environment with CUDA for the provided Bash workflows.

```bash
pip install ms-swift
```

### Train on the Released Dataset

Run the following illustrative single-GPU LoRA configuration from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 swift sft \
    --model Qwen/Qwen2.5-VL-7B-Instruct \
    --dataset train_data/theorem_data.jsonl \
    --train_type lora \
    --target_modules all-linear \
    --lora_rank 8 \
    --lora_alpha 32 \
    --torch_dtype bfloat16 \
    --system "You are a mathematics expert." \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 32 \
    --learning_rate 2e-5 \
    --max_length 4096 \
    --save_strategy epoch \
    --save_total_limit 3 \
    --logging_steps 5 \
    --output_dir output/theorem-sft-vl-7b \
    --warmup_ratio 0.05 \
    --report_to none
```

Adjust batch size and sequence length to available GPU memory. For Qwen2.5-VL MLP-only LoRA adaptation, replace `--target_modules all-linear` with `--target_modules gate_proj up_proj down_proj`.

This command is a starting point for training on the released file, not the exact configuration for every result in the paper.

### Repository Workflows

- [scripts/LLM/](scripts/LLM/) contains language-model training workflows.
- [scripts/MLLM/](scripts/MLLM/) contains vision-language-model training workflows.
- [scripts/merge.sh](scripts/merge.sh) demonstrates merging a trained LoRA adapter into its base model.

The scripts contain experiment-specific model paths, dataset paths, output directories, and GPU assignments. Set these values for your environment before running a workflow. Stage-one theorem-learning scripts consume `theorem_data.jsonl`; subsequent-stage scripts use separate training inputs and the preceding stage's checkpoint.

## Evaluation

[eval/](eval/) contains model-family-specific inference scripts for Qwen, Gemma, InternVL, LLaVA, and Ovis. [judge/](judge/) contains answer-judging and accuracy-aggregation utilities.

Configure local model and benchmark paths in the corresponding scripts for your evaluation environment. The paper evaluates mathematical reasoning on MATH-500, GSM1K, AGIEval, LiveBench-Math, and Omni-Math, and visual-spatial reasoning on GeoQA.

## Citation

If you find our work, model, or dataset useful, please cite:

```bibtex
@inproceedings{peng2026memorize,
  title     = {Memorize Theorems, Not Instances: Probing SFT Generalization through Mathematical Reasoning},
  author    = {Peng, Ruiying and Yang, Mengyu and Lei, Jing and Li, Xiaohui and Wu, Xueyu and Chen, Xinlei},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2605.09270}
}
```

## Acknowledgments

We thank the developers of [ms-swift](https://github.com/modelscope/ms-swift), [Hugging Face Transformers](https://github.com/huggingface/transformers), and the base models and benchmarks used in this work.