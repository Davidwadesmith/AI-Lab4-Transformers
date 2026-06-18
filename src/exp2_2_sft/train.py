from __future__ import annotations

import argparse
from pathlib import Path

from src.common.env import get_bool, get_float, get_int, load_env
from src.common.modeling import load_tokenizer, resolve_model_name


def format_example(example: dict) -> str:
    input_part = f"\n输入：{example['input']}" if example.get("input") else ""
    return f"用户：{example['instruction']}{input_part}\n助手：{example['output']}"


def format_prompt(example: dict) -> str:
    input_part = f"\n输入：{example['input']}" if example.get("input") else ""
    return f"用户：{example['instruction']}{input_part}\n助手："


def tokenize_example(example: dict, tokenizer, seq_length: int) -> dict:
    prompt = format_prompt(example)
    full = format_example(example)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full + (tokenizer.eos_token or ""), add_special_tokens=False, truncation=True, max_length=seq_length)["input_ids"]
    labels = full_ids.copy()
    prompt_len = min(len(prompt_ids), len(labels))
    labels[:prompt_len] = [-100] * prompt_len
    attention_mask = [1] * len(full_ids)
    pad_len = seq_length - len(full_ids)
    if pad_len > 0:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        full_ids += [pad_id] * pad_len
        labels += [-100] * pad_len
        attention_mask += [0] * pad_len
    return {"input_ids": full_ids, "labels": labels, "attention_mask": attention_mask}


def train(env: dict[str, str]) -> Path:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    output_root = Path(env.get("OUTPUT_ROOT", "outputs/exp2_2"))
    train_jsonl = output_root / "data" / "train_sft.jsonl"
    model_name = resolve_model_name(env.get("LOCAL_MODEL_PATH", ""), env.get("MODEL_NAME_OR_PATH", ""))
    checkpoint_dir = output_root / "checkpoints" / "openpangu_sft"
    tokenizer = load_tokenizer(model_name)
    dataset = load_dataset("json", data_files=str(train_jsonl), split="train")
    seq_length = get_int(env, "SEQ_LENGTH", 4096)
    tokenized = dataset.map(lambda row: tokenize_example(row, tokenizer, seq_length), remove_columns=dataset.column_names)
    bf16 = get_bool(env, "BF16", True) and torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    if get_bool(env, "GRADIENT_CHECKPOINTING", True):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    per_device = get_int(env, "PER_DEVICE_TRAIN_BATCH_SIZE", 1)
    global_batch = get_int(env, "GLOBAL_BATCH_SIZE", 4)
    num_processes = max(1, get_int(env, "NUM_PROCESSES", 4))
    grad_accum = max(1, global_batch // max(1, per_device * num_processes))
    args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        max_steps=get_int(env, "TRAIN_STEPS", 100),
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=grad_accum,
        learning_rate=get_float(env, "LEARNING_RATE", 5e-5),
        lr_scheduler_type=env.get("LR_SCHEDULER_TYPE", "cosine"),
        warmup_steps=get_int(env, "WARMUP_STEPS", 20),
        weight_decay=get_float(env, "WEIGHT_DECAY", 0.1),
        max_grad_norm=get_float(env, "MAX_GRAD_NORM", 1.0),
        adam_beta1=get_float(env, "ADAM_BETA1", 0.9),
        adam_beta2=get_float(env, "ADAM_BETA2", 0.95),
        bf16=bf16,
        fp16=not bf16 and torch.cuda.is_available(),
        logging_steps=get_int(env, "LOGGING_STEPS", 1),
        save_steps=get_int(env, "SAVE_STEPS", 100),
        save_total_limit=2,
        deepspeed=env.get("DEEPSPEED_CONFIG", "configs/deepspeed_zero3.json"),
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tokenized, tokenizer=tokenizer)
    trainer.train()
    trainer.save_model(str(checkpoint_dir))
    tokenizer.save_pretrained(str(checkpoint_dir))
    return checkpoint_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    args = parser.parse_args(argv)
    env = load_env(args.env)
    checkpoint = train(env)
    print(f"saved checkpoint: {checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
