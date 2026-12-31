import os
import json
import random
import torch

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig


# =========================
# 1. Path settings
# =========================

preference_data_path = "/root/autodl-tmp/Zihang/llm_function_calling/HR_SFT/preference_results_dict.json"

sft_model_path = "/root/autodl-tmp/Zihang/llm_function_calling/HR_SFT/finetuned_LLM/checkpoint-1000"

output_dir = "/root/autodl-tmp/Zihang/llm_function_calling/HR_SFT/DPO_LLM"


# =========================
# 2. Training settings
# =========================

seed = 42
train_ratio = 0.9

max_prompt_length = 2048
max_length = 3072

num_train_epochs = 3
per_device_train_batch_size = 1
per_device_eval_batch_size = 1
gradient_accumulation_steps = 8

learning_rate = 5e-6
warmup_ratio = 0.05
logging_steps = 5
save_steps = 50
eval_steps = 50

beta = 0.1

use_4bit = True
use_lora = True


# =========================
# 3. Reproducibility
# =========================

random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


# =========================
# 4. Load preference data
# =========================

with open(preference_data_path, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

if isinstance(raw_data, dict):
    raw_data = list(raw_data.values())

if not isinstance(raw_data, list):
    raise ValueError("preference_results_dict.json should be a list or a dict of samples.")


# =========================
# 5. Convert to DPO format
# =========================
# DPO expects:
# prompt, chosen, rejected

dpo_data = []

for i, item in enumerate(raw_data):
    required_keys = ["input", "preferred", "discarded"]
    for k in required_keys:
        if k not in item:
            raise KeyError(f"Sample {i} missing key: {k}")

    prompt = str(item["input"]).strip()
    chosen = str(item["preferred"]).strip()
    rejected = str(item["discarded"]).strip()

    if len(prompt) == 0 or len(chosen) == 0 or len(rejected) == 0:
        continue

    # Avoid identical chosen/rejected samples
    if chosen == rejected:
        continue

    dpo_data.append({
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected
    })

print(f"Loaded raw samples: {len(raw_data)}")
print(f"Valid DPO samples: {len(dpo_data)}")

if len(dpo_data) == 0:
    raise ValueError("No valid DPO samples found.")


# =========================
# 6. Train/eval split
# =========================

random.shuffle(dpo_data)

train_size = int(len(dpo_data) * train_ratio)

train_data = dpo_data[:train_size]
eval_data = dpo_data[train_size:]

if len(eval_data) == 0:
    eval_data = train_data[: min(10, len(train_data))]

train_dataset = Dataset.from_list(train_data)
eval_dataset = Dataset.from_list(eval_data)

print(f"Train samples: {len(train_dataset)}")
print(f"Eval samples: {len(eval_dataset)}")


# =========================
# 7. Load tokenizer
# =========================

tokenizer = AutoTokenizer.from_pretrained(
    sft_model_path,
    trust_remote_code=True,
    use_fast=False
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "left"


# =========================
# 8. Load SFT model as policy model
# =========================

if use_4bit:
    from transformers import BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        sft_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )

    model = prepare_model_for_kbit_training(model)

else:
    model = AutoModelForCausalLM.from_pretrained(
        sft_model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True
    )


model.config.use_cache = False


# =========================
# 9. Add LoRA
# =========================

if use_lora:
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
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
# 10. DPO training config
# =========================

training_args = DPOConfig(
    output_dir=output_dir,

    per_device_train_batch_size=per_device_train_batch_size,
    per_device_eval_batch_size=per_device_eval_batch_size,
    gradient_accumulation_steps=gradient_accumulation_steps,

    num_train_epochs=num_train_epochs,
    learning_rate=learning_rate,
    warmup_ratio=warmup_ratio,

    logging_steps=logging_steps,
    save_steps=save_steps,
    eval_steps=eval_steps,
    evaluation_strategy="steps" if len(eval_dataset) > 0 else "no",

    save_total_limit=3,

    bf16=torch.cuda.is_available(),
    fp16=False,

    remove_unused_columns=False,

    gradient_checkpointing=True,
    optim="paged_adamw_8bit" if use_4bit else "adamw_torch",

    report_to="none",

    beta=beta,
    max_prompt_length=max_prompt_length,
    max_length=max_length
)


# =========================
# 11. Create DPO trainer
# =========================

trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer
)


# =========================
# 12. Train
# =========================

trainer.train()


# =========================
# 13. Save final model
# =========================

final_output_dir = os.path.join(output_dir, "final")

trainer.save_model(final_output_dir)
tokenizer.save_pretrained(final_output_dir)

print(f"DPO training finished.")
print(f"Final model saved to: {final_output_dir}")