# Kaggle AIMO3 Math Reasoning Competition

## GPT-OSS-120B Tool-Using Math Reasoning System

A mathematical reasoning system built around **GPT-OSS-120B**, **LoRA supervised fine-tuning**, **Harmony-format Python tool calls**, and **vLLM inference with persistent Jupyter execution**.

<p align="center">
  <img src="./images/generated_hero.png" alt="GPT-OSS-120B tool-using math reasoning system" width="900">
</p>

[View the project presentation](./presentation.pdf)

## Results

- Kaggle AIMO3 competition score: **40.5 / 50**
- AIME 2025: **100% majority-vote accuracy**
- AIME 2026: **100% majority-vote accuracy**
- Omni-Math difficulty >= 7:
  - Evaluated on **143 problems**
  - **40 attempts per problem**
  - Average answer entropy reduced from **0.742 to 0.688**
  - Python-error attempts reduced from **50.11% to 38.64%**

<p align="center">
  <img src="./images/results.png" alt="AIMO3 evaluation results on AIME and Omni-Math" width="900">
</p>

## Problem

Mathematical reasoning benchmarks often require more than text generation. A strong solver must:

1. reason over long multi-step solutions;
2. call Python when symbolic or numerical computation is useful;
3. preserve a valid tool-call format;
4. recover from execution errors; and
5. aggregate multiple stochastic attempts into one reliable answer.

The project therefore treats mathematical problem solving as a combined **language-model reasoning**, **tool-use**, and **inference-system** problem.

## System Overview

```text
Math problem
    |
    v
GPT-OSS-120B reasoning
    |
    +----> Python/Jupyter tool call
    |          |
    |          v
    |      Tool output
    |          |
    +----------+
    |
    v
Verified final answer
    |
    v
Multi-attempt voting
```

### Main Components

- **Base model:** GPT-OSS-120B
- **Fine-tuning:** LoRA SFT
- **Training format:** Harmony tool-calling traces
- **Execution environment:** persistent Jupyter kernels
- **Inference engine:** vLLM
- **Long-context training:** maximum sequence length of 65,536 tokens
- **Training hardware:** 8 x RTX PRO 6000 Blackwell GPUs
- **Precision:** bf16

## Training Data Pipeline

<p align="center">
  <img src="./images/methodology.png" alt="Hierarchical re-inference and hard-case sampling strategy" width="900">
</p>

The data pipeline started from **522 Project Euler and AIMO3-style questions**. Each question was sampled with **8 attempts**, and the number of correct attempts became a difficulty signal.

```text
Question
  -> 8 GPT-OSS-120B attempts
  -> verify final answers and tool flow
  -> estimate question difficulty
  -> re-infer difficult cases
  -> select high-quality correct traces
  -> convert to Harmony JSONL
  -> assistant-only LoRA SFT
```

### Difficulty-Focused Sampling

- **Easy questions:** skipped when already solved reliably
- **Medium questions:** retained only the best correct traces
- **Hard questions:** retained more heavily because correct traces were rare
- **Unsolved questions:** used ChatGPT only to provide a solved scaffold

Trace quality was ranked using:

- answer correctness;
- fewer Python execution errors; and
- shorter, more efficient reasoning when correctness was equal.

## ChatGPT-Assisted Trace Continuation

For questions with no correct first-pass GPT-OSS trace, ChatGPT supplied a solved scaffold. The scaffold was **not directly used as the final training sample**.

Instead:

1. the ChatGPT trace was randomly truncated;
2. GPT-OSS-120B continued the partial solution;
3. the continuation and final answer were verified; and
4. only the verified GPT-OSS continuation became a training example.

This preserved the target model's reasoning and tool-use style while still providing a starting point for difficult questions.

## LoRA Training

The final training pipeline used:

- LoRA rank **16**
- LoRA alpha **32**
- learning rate **5e-5**
- assistant-only loss masking
- staged sequence-length buckets
- resume-aware checkpoints

The loss was applied to:

- assistant reasoning;
- Python tool calls; and
- verified final answers.

The following content was masked:

- system prompts;
- user questions; and
- Python tool outputs.

## Staged Bucket Training

Long traces were grouped by sequence length to control memory use:

| Trace length | Batch size | Gradient accumulation | Purpose |
|---|---:|---:|---|
| < 4K | 16 | 1 | Short traces |
| 4K-8K | 8 | 1 | Medium traces |
| 8K-16K | 8 | 1 | Longer reasoning |
| 16K-32K | 4 | 2 | Memory control |
| 32K-64K | 2 | 4 | Very long traces |

## Inference and Evaluation

The evaluation system combined:

- vLLM generation;
- persistent Jupyter kernels;
- multiple independent seeds;
- answer parsing and verification; and
- entropy-aware aggregation.

For AIME and Omni-Math, each problem was evaluated with **5 runs x 8 attempts**, producing **40 attempts per problem**.

## Key Takeaways

- Fine-tuning preserved **100% AIME majority-vote accuracy** while reducing uncertainty.
- The largest operational gain appeared in Python reliability on difficult Omni-Math questions.
- Difficulty-aware sampling concentrated training on cases where additional supervision was most valuable.
- Tool-use quality and inference orchestration were as important as the model weights.

## Technologies

`Python` `PyTorch` `GPT-OSS-120B` `LoRA` `vLLM` `Harmony` `Jupyter` `Long-Context SFT` `Tool Calling`

## Visual Assets

- `images/generated_hero.png`: generated project banner for the README
- `images/methodology.png`: methodology diagram from the presentation
- `images/results.png`: evaluation/results slide from the presentation
