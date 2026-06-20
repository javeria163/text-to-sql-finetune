import json
import re
import os
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER = "javeria163/text-to-sql"

with open("data/eval.json") as f:
    eval_data = json.load(f)

def normalize_sql(sql):
    sql = sql.lower().strip()
    sql = re.sub(r'\s+', ' ', sql)
    sql = sql.rstrip(';')
    return sql

def exact_match(pred, gold):
    return normalize_sql(pred) == normalize_sql(gold)

print("Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, trust_remote_code=True)

print("Loading fine-tuned adapter from Hugging Face...")
model = PeftModel.from_pretrained(base_model, ADAPTER, token=HF_TOKEN)
model.eval()

def ask_model(question, context):
    prompt = f"""### Task: Convert the question to SQL using the table schema.

### Schema:
{context}

### Question:
{question}

### SQL:
"""
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.01,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    sql = full_output.split("### SQL:")[-1].strip()
    return sql

print("Evaluating fine-tuned model...")
results = []
correct = 0

for item in tqdm(eval_data):
    try:
        pred = ask_model(item["question"], item["context"])
        is_correct = exact_match(pred, item["query"])
        if is_correct:
            correct += 1
        results.append({
            "question": item["question"],
            "expected": item["query"],
            "predicted": pred,
            "correct": is_correct
        })
    except Exception as e:
        results.append({
            "question": item["question"],
            "expected": item["query"],
            "predicted": f"ERROR: {e}",
            "correct": False
        })

score = correct / len(eval_data) * 100
print(f"\nFine-tuned Model Score: {score:.1f}%")

with open("data/finetuned_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Results saved to data/finetuned_results.json")