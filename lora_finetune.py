import json
from pathlib import Path
from dataclasses import dataclass

import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, TaskType, get_peft_model

DATA_PATH = Path("./data/all_scenarios_SFT_fixed.jsonl")
BASE_MODEL = "/root/autodl-tmp/Qwen/Qwen2.5-7B-Instruct"     # change if needed
OUTPUT_DIR = "./outputs/qwen2.5_sft_lora"

MAX_SEQ_LEN = 2048
BATCH_SIZE = 1
GRAD_ACCUM = 1
LR = 1e-4
NUM_EPOCHS = 3
WARMUP_RATIO = 0.03

def load_conversations(jsonl_path: Path) -> Dataset:
    raw = []
    with jsonl_path.open("r") as f:
        for line in f:
            if line.strip():
                raw.append(json.loads(line))
    return Dataset.from_list(raw)

def conversation_to_text(convo):
    """
    Convert MAS conversation dicts into chat-formatted text for causal LM.
    Format: [system] ... [user] ... [assistant] ...
    """
    messages = []
    for turn in convo["conversations"]:
        role = turn["from"]
        content = turn["value"]
        if role == "system":
            messages.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "human":
            messages.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "gpt":
            messages.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
    messages.append("<|im_start|>assistant\n")  # encourage continuation
    return "".join(messages)

def tokenize_dataset(dataset, tokenizer):
    def _tokenize(batch):
        # Reconstruct full records from the batch
        num_examples = len(batch["conversations"])
        texts = []
        for i in range(num_examples):
            # Reconstruct each record
            record = {
                k: v[i] if isinstance(v, list) and i < len(v) else v 
                for k, v in batch.items()
            }
            texts.append(conversation_to_text(record))
        
        tokenized = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_SEQ_LEN,
            return_tensors=None,  # Returns lists, not tensors for datasets library
        )
        # Copy input_ids to create labels
        tokenized["labels"] = [ids.copy() for ids in tokenized["input_ids"]]
        return tokenized

    return dataset.map(
        _tokenize,
        batched=True,
        remove_columns=dataset.column_names,
    )

def main():
    dataset = load_conversations(DATA_PATH)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=4,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    tokenized = tokenize_dataset(dataset, tokenizer)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LR,
        warmup_ratio=WARMUP_RATIO,
        bf16=torch.cuda.is_available(),
        logging_steps=10,
        save_steps=500,
        save_total_limit=3,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()