import json
import os
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

# Load data
with open("data/train.json") as f:
    train_data = json.load(f)

def format_prompt(example):
    return {
        "text": f"""### Task: Convert the question to SQL using the table schema.

### Schema:
{example['context']}

### Question:
{example['question']}

### SQL:
{example['query']}"""
    }

# Convert to HuggingFace dataset
dataset = Dataset.from_list([format_prompt(x) for x in train_data])

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True)

# LoRA config
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Training
args = TrainingArguments(
    output_dir="outputs",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=50,
    save_steps=500,
    warmup_steps=100,
    lr_scheduler_type="cosine",
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=args,
    tokenizer=tokenizer,
    dataset_text_field="text",
    max_seq_length=512,
)

print("Starting training...")
trainer.train()

print("Saving model...")
trainer.save_model("outputs/final_model")
print("Done! Model saved to outputs/final_model")