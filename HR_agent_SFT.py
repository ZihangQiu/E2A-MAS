import os
import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType

# =========================
# 路径设置
# =========================
model_path = "/root/autodl-tmp/Qwen/Qwen2.5-7B-Instruct"
data_path = "/root/autodl-tmp/Zihang/llm_function_calling/HR_SFT/data/HR_training_dict.json"
output_dir = "/root/autodl-tmp/Zihang/llm_function_calling/HR_SFT/finetuned_LLM"

os.makedirs(output_dir, exist_ok=True)

# =========================
# 加载 tokenizer 和 base model
# =========================
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True,
    use_fast=False
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()

# =========================
# LoRA 配置
# =========================
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",

    # Qwen2.5 常用 LoRA 注入层
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# =========================
# 读取数据
# =========================
with open(data_path, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

dataset = Dataset.from_list(raw_data)

# =========================
# 构造 Qwen chat 格式
# =========================
def preprocess(example):
    user_content = example["input"]
    assistant_content = example["ground_truth"]

    messages = [
        {
            "role": "system",
            "content": "You are an expert assistant for judging neural network training behavior based on gradient changes, training calls, and model performance summaries."
        },
        {
            "role": "user",
            "content": user_content
        },
        {
            "role": "assistant",
            "content": assistant_content
        }
    ]

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    prompt_messages = [
        {
            "role": "system",
            "content": "You are an expert assistant for judging neural network training behavior based on gradient changes, training calls, and model performance summaries."
        },
        {
            "role": "user",
            "content": user_content
        }
    ]

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )

    full_tokens = tokenizer(
        full_text,
        truncation=True,
        max_length=4096,
        padding=False
    )

    prompt_tokens = tokenizer(
        prompt_text,
        truncation=True,
        max_length=4096,
        padding=False
    )

    input_ids = full_tokens["input_ids"]
    attention_mask = full_tokens["attention_mask"]

    labels = input_ids.copy()
    prompt_len = len(prompt_tokens["input_ids"])

    # 只训练 assistant 回复部分
    labels[:prompt_len] = [-100] * prompt_len

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

tokenized_dataset = dataset.map(
    preprocess,
    remove_columns=dataset.column_names
)

# =========================
# Data collator
# =========================
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    label_pad_token_id=-100
)

# =========================
# TrainingArguments
# =========================
training_args = TrainingArguments(
    output_dir=output_dir,

    # 总步数
    max_steps=1000,

    # LoRA 可以稍微比全量微调大一点，但这里仍然保持慢速稳定
    learning_rate=1e-5,
    warmup_steps=100,

    # batch 设置
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,

    # 优化器
    optim="adamw_torch",

    # 稳定训练，避免梯度变化过大
    max_grad_norm=0.5,
    weight_decay=0.01,

    # bf16
    bf16=True,
    fp16=False,

    # 每 200 步保存一次 LoRA adapter
    save_steps=100,
    save_total_limit=20,

    # 日志
    logging_steps=10,
    logging_dir=os.path.join(output_dir, "logs"),

    # 不做 eval
    evaluation_strategy="no",

    # 学习率调度
    lr_scheduler_type="cosine",

    # 其他
    report_to="none",
    remove_unused_columns=False,
    gradient_checkpointing=True,

    # 保存 safetensors
    save_safetensors=True
)

# =========================
# Trainer
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator
)

# =========================
# 开始训练
# =========================
trainer.train()

# =========================
# 只保存 LoRA adapter，不保存完整模型
# =========================
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"LoRA training finished. LoRA adapter saved to: {output_dir}")