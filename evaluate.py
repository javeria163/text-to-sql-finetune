import json
import os
import re
from groq import Groq
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

with open("data/eval.json") as f:
    eval_data = json.load(f)

def normalize_sql(sql):
    sql = sql.lower().strip()
    sql = re.sub(r'\s+', ' ', sql)
    sql = sql.rstrip(';')
    return sql

def exact_match(pred, gold):
    return normalize_sql(pred) == normalize_sql(gold)

def ask_groq(question, context):
    prompt = f"""Convert the question to SQL using the table schema. Return ONLY the SQL query, nothing else.

Schema:
{context}

Question:
{question}

SQL:"""
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=200
    )
    return response.choices[0].message.content.strip()

print("Evaluating Groq (Llama-3.3-70B)...")
groq_results = []
groq_correct = 0

for item in tqdm(eval_data):
    try:
        pred = ask_groq(item["question"], item["context"])
        correct = exact_match(pred, item["query"])
        if correct:
            groq_correct += 1
        groq_results.append({
            "question": item["question"],
            "expected": item["query"],
            "predicted": pred,
            "correct": correct
        })
    except Exception as e:
        groq_results.append({
            "question": item["question"],
            "expected": item["query"],
            "predicted": f"ERROR: {e}",
            "correct": False
        })

groq_score = groq_correct / len(eval_data) * 100

print(f"\nGroq Llama-3.3-70B Score: {groq_score:.1f}%")

with open("data/groq_results.json", "w") as f:
    json.dump(groq_results, f, indent=2)

print("Results saved to data/groq_results.json")
print("\nRun this again after fine-tuning to compare your model!")