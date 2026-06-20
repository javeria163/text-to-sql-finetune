import gradio as gr
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER = "javeria163/text-to-sql"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, trust_remote_code=True)
model = PeftModel.from_pretrained(base_model, ADAPTER)
model.eval()
print("Model loaded!")

def generate_sql(schema, question):
    if not schema.strip() or not question.strip():
        return "Please provide both a schema and a question."

    prompt = f"""### Task: Convert the question to SQL using the table schema.

### Schema:
{schema}

### Question:
{question}

### SQL:
"""
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    sql = full_output.split("### SQL:")[-1].strip()
    return sql

examples = [
    ["CREATE TABLE employees (id INT, name TEXT, department TEXT, salary INT)", "What is the average salary in the Engineering department?"],
    ["CREATE TABLE orders (id INT, customer_id INT, city TEXT, total REAL)", "How many orders came from Lahore?"],
    ["CREATE TABLE students (id INT, name TEXT, grade INT, gpa REAL)", "List all students with a GPA above 3.5"],
]

demo = gr.Interface(
    fn=generate_sql,
    inputs=[
        gr.Textbox(label="Table Schema", placeholder="CREATE TABLE users (id INT, name TEXT, age INT)", lines=3),
        gr.Textbox(label="Question", placeholder="How many users are older than 25?", lines=2),
    ],
    outputs=gr.Code(label="Generated SQL", language="sql"),
    title="🔍 Text-to-SQL: Fine-tuned Qwen2.5-0.5B",
    description="A 0.5B parameter model fine-tuned with LoRA on 78K text-to-SQL examples. Scores 84% exact-match accuracy on a 100-question eval set — outperforming Llama-3.3-70B (32%) on the same benchmark, despite being 140x smaller.",
    examples=examples,
    article="Model: [javeria163/text-to-sql](https://huggingface.co/javeria163/text-to-sql) | Trained on [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context)"
)

if __name__ == "__main__":
    demo.launch()