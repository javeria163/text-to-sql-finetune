# 🔍 Text-to-SQL: Fine-tuned Qwen2.5-0.5B

A small, specialized AI model fine-tuned with LoRA to convert plain English questions into SQL queries — outperforming Llama-3.3-70B (a 140x larger general-purpose model) on the same benchmark.

---

## 📸 Demo

### 💻 Local Demo Running
![Local Demo](screenshot1.png)

### 🤗 Hugging Face Model Page
![Model Page](screenshot2.png)

### 📊 Benchmark Results
![Benchmark Chart](screenshot3.png)

### 🌐 Live Hugging Face Space Demo
![Live Demo](screenshot4.png)

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 LoRA Fine-tuning | Specializes a 0.5B model on text-to-SQL using parameter-efficient training |
| 📊 Three-Way Benchmark | Compares base model vs fine-tuned vs Llama-3.3-70B on identical questions |
| 🎯 84% Accuracy | Exact-match accuracy on a 100-question held-out eval set |
| 🤗 Hugging Face Deployment | Model pushed publicly with a full model card |
| 🎮 Live Interactive Demo | Anyone can try it instantly via Gradio on Hugging Face Spaces |
| 💰 100% Free Stack | Free Colab GPU, free Groq API, free Hugging Face hosting |

---

## 🧠 How It Works
b-mc2/sql-create-context Dataset → 78,477 Examples

↓

Qwen2.5-0.5B-Instruct (Base Model)

↓

LoRA Fine-tuning (r=16, alpha=32) on Google Colab T4 GPU

↓

3 Epochs → Loss 1.73 → 0.69

↓

Push to Hugging Face Hub

↓

Benchmark vs Llama-3.3-70B (Groq) on 100 Questions

↓

Gradio Live Demo on Hugging Face Spaces

---

## 🔥 Benchmark Results

| Model | Exact-Match Accuracy |
|---|---|
| Llama-3.3-70B (zero-shot, via Groq) | 32.0% |
| **Qwen2.5-0.5B (fine-tuned, this project)** | **84.0%** |

A model **140x smaller** outperforms a massive general-purpose model by **52 percentage points** on this specific task — proving that targeted fine-tuning beats raw scale for narrow, well-defined problems.

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/javeria163/text-to-sql-finetune
cd text-to-sql-finetune
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install datasets transformers peft trl torch accelerate groq python-dotenv pandas tqdm gradio
```

### 4. Set up `.env`
GROQ_API_KEY=your_groq_key_here

HF_TOKEN=your_huggingface_token_here

Get a Groq API key at [console.groq.com](https://console.groq.com)
Get a Hugging Face token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

### 5. Prepare the dataset
```bash
python prepare_data.py
```

### 6. Run the Groq baseline evaluation
```bash
python evaluate.py
```

### 7. Fine-tune the model
Training runs on free Google Colab (not locally — no GPU required on your machine). Open `train_colab.ipynb` in [Google Colab](https://colab.research.google.com), enable a T4 GPU, and run all cells.

### 8. Evaluate the fine-tuned model
```bash
python evaluate_finetuned.py
```

### 9. Try the demo locally
```bash
python app.py
```
Open `http://127.0.0.1:7860`

---

## 🎮 How to Use

**Run individual steps:**
```bash
python prepare_data.py        # Download and split the dataset
python evaluate.py            # Benchmark Llama-3.3-70B baseline
python evaluate_finetuned.py  # Benchmark the fine-tuned model
python app.py                 # Launch the local Gradio demo
```

**Try the live hosted demo (no setup required):**
👉 [huggingface.co/spaces/javeria163/text-to-sql-demo](https://huggingface.co/spaces/javeria163/text-to-sql-demo)

---

## 🛠️ Tech Stack

- **Python 3.11**
- **Qwen2.5-0.5B-Instruct** — base model
- **PEFT / LoRA** — parameter-efficient fine-tuning (r=16, alpha=32)
- **TRL (SFTTrainer)** — supervised fine-tuning
- **Google Colab (T4 GPU)** — free training compute
- **Groq API** (llama-3.3-70b-versatile) — benchmark comparison model
- **Hugging Face Hub** — model hosting
- **Gradio** — interactive demo interface
- **Hugging Face Spaces** — live demo hosting

---

## 📁 Project Structure
text-to-sql-finetune/

├── data/

│   ├── train.json          # 78,477 training examples (gitignored, too large)

│   ├── eval.json            # 100-question held-out eval set

│   ├── groq_results.json    # Llama-3.3-70B predictions on eval set

│   └── finetuned_results.json  # Fine-tuned model predictions on eval set

├── prepare_data.py          # Downloads and splits the dataset

├── train.py                 # Local training script (reference only)

├── train_colab.ipynb        # Colab notebook used for actual GPU training

├── evaluate.py               # Benchmarks Llama-3.3-70B baseline via Groq

├── evaluate_finetuned.py     # Benchmarks the fine-tuned model

├── app.py                    # Gradio demo app

├── requirements.txt          # Demo dependencies

├── results.json               # Final benchmark summary

├── .env                       # API keys (never committed)

└── README.md                  # Project documentation

---

## 📊 Results

- **78,477 examples** used for fine-tuning
- **100-question** held-out evaluation set
- **32.0%** baseline accuracy (Llama-3.3-70B, zero-shot)
- **84.0%** fine-tuned model accuracy (52-point improvement)
- **140x smaller** model than the baseline it outperforms
- Training loss reduced from **1.73 → 0.69** over 3 epochs
- **82.9%** mean token accuracy during training

---

## 🔗 Links

- [Fine-tuned model on Hugging Face](https://huggingface.co/javeria163/text-to-sql)
- [Live interactive demo](https://huggingface.co/spaces/javeria163/text-to-sql-demo)
- [Training dataset](https://huggingface.co/datasets/b-mc2/sql-create-context)

---

## 👩‍💻 Author

**javeria163** — [github.com/javeria163](https://github.com/javeria163)
