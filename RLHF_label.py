import os
import re
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# Path settings
# =========================

input_path = "/root/autodl-tmp/Zihang/llm_function_calling/HR_SFT/results_dict.json"

output_path = "/root/autodl-tmp/Zihang/llm_function_calling/HR_SFT/preference_results_dict.json"

audit_path = "/root/autodl-tmp/Zihang/llm_function_calling/HR_SFT/preference_judge_audit.json"

base_model_path = "/root/autodl-tmp/Qwen/Qwen2.5-7B-Instruct"


# =========================
# Generation settings
# =========================

MAX_NEW_TOKENS = 256
TEMPERATURE = 0.0
DO_SAMPLE = False

# 如果 judge 返回 tie_bad / tie_good / uncertain，是否强制选择一个更接近 ground_truth 的 output
# 你的目标是必须生成 preferred / discarded，所以建议 True
FORCE_CHOOSE_WHEN_TIE = True


# =========================
# Load data
# =========================

with open(input_path, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

if isinstance(raw_data, list):
    data_type = "list"
    data_items = list(enumerate(raw_data))
elif isinstance(raw_data, dict):
    data_type = "dict"
    data_items = list(raw_data.items())
else:
    raise ValueError("Unsupported JSON format. The root object should be either a list or a dict.")


# =========================
# Load Qwen model
# =========================

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    base_model_path,
    trust_remote_code=True
)

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True
)

model.eval()

print("Model loaded successfully.")


# =========================
# Prompt construction
# =========================

def build_judge_prompt(sample):
    input_text = sample.get("input", "")
    ground_truth = sample.get("ground_truth", "")
    output_1 = sample.get("output_1", "")
    output_2 = sample.get("output_2", "")

    prompt = f"""
You are a strict evaluator for RLHF preference data.

You will be given:
1. input: the original context
2. ground_truth: the desired target answer
3. output_1: candidate answer 1
4. output_2: candidate answer 2

Your task:
Decide which candidate answer better matches the ground_truth.

Important evaluation rules:
- The final decision must match the ground_truth.
- Do not prefer an answer only because it shares similar words with ground_truth.
- Focus on logical consistency with ground_truth.
- Pay special attention to key decisions such as:
  - whether retraining is required or not required
  - whether cyclic loss is detected
  - whether the best epoch is too early
  - whether the model converged sufficiently
  - whether the checkpoint decision is correct
  - whether the tool_call is preserved or correctly referenced
- If both candidates are wrong, still choose the relatively better one if possible.
- If both candidates are almost equally good, still choose the one that is slightly closer to ground_truth.
- You must choose either output_1 or output_2.

Return only valid JSON.
Do not include markdown.
Do not include explanations outside the JSON.

The JSON format must be:
{{
  "preferred": "output_1" or "output_2",
  "confidence": a float between 0 and 1,
  "reason": "brief reason"
}}

[input]
{input_text}

[ground_truth]
{ground_truth}

[output_1]
{output_1}

[output_2]
{output_2}
"""
    return prompt.strip()


# =========================
# LLM inference
# =========================

def call_qwen_judge(prompt):
    messages = [
        {
            "role": "system",
            "content": "You are a strict and careful preference judge for RLHF data."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            temperature=TEMPERATURE if DO_SAMPLE else None,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return response.strip()


# =========================
# JSON parser
# =========================

def extract_json_from_response(response):
    """
    Try to parse JSON from model response.
    Handles cases where the model adds extra text accidentally.
    """
    response = response.strip()

    # Direct parse
    try:
        return json.loads(response)
    except Exception:
        pass

    # Extract first JSON object
    match = re.search(r"\{.*\}", response, flags=re.DOTALL)
    if match:
        json_str = match.group(0)
        try:
            return json.loads(json_str)
        except Exception:
            pass

    return None


# =========================
# Backup simple lexical fallback
# =========================

def simple_fallback_choice(sample):
    """
    Used only if the judge output cannot be parsed.
    This is not the main decision method.
    It checks some important decision-level keywords.
    """
    gt = sample.get("ground_truth", "").lower()
    o1 = sample.get("output_1", "").lower()
    o2 = sample.get("output_2", "").lower()

    required_patterns = [
        "retraining is required",
        "retrain",
        "retraining required",
        "needs to be retrained",
        "model may not have converged",
        "not have converged",
    ]

    no_retrain_patterns = [
        "no retraining is required",
        "retraining is not required",
        "not need retraining",
        "does not need retraining",
        "restore directly",
        "converged normally",
    ]

    def score(output):
        s = 0

        # If ground_truth requires retraining
        if any(p in gt for p in required_patterns):
            if any(p in output for p in required_patterns):
                s += 3
            if any(p in output for p in no_retrain_patterns):
                s -= 3

        # If ground_truth does not require retraining
        if any(p in gt for p in no_retrain_patterns):
            if any(p in output for p in no_retrain_patterns):
                s += 3
            if any(p in output for p in required_patterns):
                s -= 3

        # Keyword overlap as weak signal
        gt_words = set(re.findall(r"[a-zA-Z_]+", gt))
        out_words = set(re.findall(r"[a-zA-Z_]+", output))
        if len(gt_words) > 0:
            overlap = len(gt_words & out_words) / len(gt_words)
            s += overlap

        return s

    s1 = score(o1)
    s2 = score(o2)

    if s1 >= s2:
        return {
            "preferred": "output_1",
            "confidence": 0.3,
            "reason": "Fallback rule selected output_1 because judge JSON could not be parsed."
        }
    else:
        return {
            "preferred": "output_2",
            "confidence": 0.3,
            "reason": "Fallback rule selected output_2 because judge JSON could not be parsed."
        }


# =========================
# Main conversion
# =========================

converted_items = {}
audit_items = {}

num_output_1 = 0
num_output_2 = 0
num_fallback = 0
num_parse_failed = 0

for key, sample in tqdm(data_items, desc="Judging preferences"):
    if not isinstance(sample, dict):
        raise ValueError(f"Sample {key} is not a dict.")

    required_keys = ["input", "ground_truth", "output_1", "output_2"]
    for rk in required_keys:
        if rk not in sample:
            raise KeyError(f"Sample {key} does not contain required key: {rk}")

    prompt = build_judge_prompt(sample)

    raw_response = call_qwen_judge(prompt)
    judge_result = extract_json_from_response(raw_response)

    used_fallback = False

    if judge_result is None:
        num_parse_failed += 1
        judge_result = simple_fallback_choice(sample)
        used_fallback = True
        num_fallback += 1

    preferred_label = str(judge_result.get("preferred", "")).strip()

    if preferred_label not in ["output_1", "output_2"]:
        if FORCE_CHOOSE_WHEN_TIE:
            judge_result = simple_fallback_choice(sample)
            preferred_label = judge_result["preferred"]
            used_fallback = True
            num_fallback += 1
        else:
            # This branch is kept for safety, but normally not used.
            preferred_label = "output_1"

    if preferred_label == "output_1":
        preferred_text = sample["output_1"]
        discarded_text = sample["output_2"]
        num_output_1 += 1
    else:
        preferred_text = sample["output_2"]
        discarded_text = sample["output_1"]
        num_output_2 += 1

    new_sample = {
        "input": sample["input"],
        "ground_truth": sample["ground_truth"],
        "preferred": preferred_text,
        "discarded": discarded_text
    }

    audit_sample = {
        "input": sample["input"],
        "ground_truth": sample["ground_truth"],
        "output_1": sample["output_1"],
        "output_2": sample["output_2"],
        "preferred_label": preferred_label,
        "confidence": judge_result.get("confidence", None),
        "reason": judge_result.get("reason", ""),
        "raw_judge_response": raw_response,
        "used_fallback": used_fallback
    }

    converted_items[key] = new_sample
    audit_items[key] = audit_sample


# =========================
# Restore original root format
# =========================

if data_type == "list":
    converted_data = [converted_items[i] for i in range(len(converted_items))]
    audit_data = [audit_items[i] for i in range(len(audit_items))]
else:
    converted_data = converted_items
    audit_data = audit_items


# =========================
# Save
# =========================

os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(converted_data, f, ensure_ascii=False, indent=2)

with open(audit_path, "w", encoding="utf-8") as f:
    json.dump(audit_data, f, ensure_ascii=False, indent=2)


# =========================
# Summary
# =========================

print("\nPreference conversion finished.")
print(f"Input file: {input_path}")
print(f"Output file: {output_path}")
print(f"Audit file: {audit_path}")
print(f"Total samples: {len(data_items)}")
print(f"Preferred output_1: {num_output_1}")
print(f"Preferred output_2: {num_output_2}")
print(f"Parse failed: {num_parse_failed}")
print(f"Fallback used: {num_fallback}")