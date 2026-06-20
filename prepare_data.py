from datasets import load_dataset
import json
import os

os.makedirs("data", exist_ok=True)

print("Loading dataset...")
dataset = load_dataset("b-mc2/sql-create-context", split="train")

def format_example(example):
    return {
        "question": example["question"],
        "context": example["context"],
        "query": example["answer"]
    }

print("Processing data...")
all_data = [format_example(x) for x in dataset]

# 90% train, 100 for eval
train_data = all_data[:-100]
eval_data = all_data[-100:]

with open("data/train.json", "w") as f:
    json.dump(train_data, f, indent=2)

with open("data/eval.json", "w") as f:
    json.dump(eval_data, f, indent=2)

print(f"Training examples: {len(train_data)}")
print(f"Eval examples: {len(eval_data)}")
print("Done! Data saved to data/ folder")