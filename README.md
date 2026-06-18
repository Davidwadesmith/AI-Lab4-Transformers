# AI-Lab4-Transformers

Transformers/Accelerate implementation for the OpenPangu lab notebooks:

- Experiment 2-1: Prompt Engineering / text generation and data synthesis.
- Experiment 2-2: openPangu-7B copywriting SFT and evaluation.
- Homework sections for both notebooks.

This repository is intentionally independent from the Ascend MindSpeed/mcore workflow. It targets a CUDA server such as `4 x RTX A6000 48GB`.

## Python Version

Use Python 3.10 or 3.11. The scripts intentionally reject Python 3.13 by default because current DeepSpeed/Transformers training stacks are much less predictable there.

By default the scripts use `uv` to install Python 3.10 and create `.venv`, so the server does not need a system `python3.10` command.

If `uv` is unavailable, the bootstrap script installs it with the official installer. To disable `uv` and use a system Python instead, set:

```bash
USE_UV=0
PYTHON_BIN=python3.10
```

in the env file, or replace it with `python3.11` if that is the available stable interpreter.

## Hardware Notes

The SFT script defaults to conservative A6000 settings:

- `bf16`
- DeepSpeed ZeRO-3
- 4 processes
- global batch size `4`
- per-device batch size `1`
- sequence length `4096`
- training steps `100`

For closer alignment with the original notebook, set `SEQ_LENGTH=8192`, but that may OOM on 48GB cards.

## Quick Start

```bash
git clone https://github.com/Davidwadesmith/AI-Lab4-Transformers.git
cd AI-Lab4-Transformers
cp configs/exp2_1.env.example configs/exp2_1.env
cp configs/exp2_2.env.example configs/exp2_2.env
```

Run the prompt experiment:

```bash
bash scripts/run_exp2_1_prompt.sh configs/exp2_1.env
```

Run the prompt homework:

```bash
bash scripts/run_exp2_1_homework.sh configs/exp2_1.env
```

Run SFT:

```bash
bash scripts/run_exp2_2_sft.sh configs/exp2_2.env
```

Run SFT homework workflows:

```bash
bash scripts/run_exp2_2_homework_multiscene.sh configs/exp2_2.env
bash scripts/run_exp2_2_homework_multitask.sh configs/exp2_2.env
```

## Output

Each workflow writes artifacts under `outputs/`:

- JSONL generations
- CSV metrics
- Markdown reports
- human review templates
- SFT checkpoints

## Assignment Scope

The original notebooks recommend Ascend 910B and MindSpeed-LLM. This repository completes the same task flow with HF-format checkpoints on CUDA:

```text
HF model -> Transformers generation/SFT -> HF checkpoint -> evaluation/report
```

It does not perform HF-to-mcore or mcore-to-HF conversion.
