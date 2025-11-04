# 🌐 Multilingual Language Model (Mini Project)

This repository contains the code and documentation for a **multilingual autoregressive language model** developed as part of the *Language Models and Agents* mini-project at IIIT Hyderabad.  
The model was trained from scratch on a multilingual corpus spanning **English**, **Telugu**, and **Sindhi**, and later fine-tuned on reasoning-based tasks.

---

## 🧠 Project Overview

The objective of this project was to build a small-scale Transformer-based **decoder-only language model** capable of multilingual understanding and reasoning.  
It covers the complete workflow — from data collection and tokenizer training to model pretraining, fine-tuning, and evaluation.

---

## ⚙️ Model Details

- **Architecture:** Decoder-only Transformer (Qwen-style)
- **Parameters:** ~125M  
- **Hidden Size:** 768  
- **Layers:** 12  
- **Attention Heads:** 12  
- **Context Length:** 1024 tokens  
- **Vocabulary Size:** 52,000 (custom BPE tokenizer)
- **Framework:** PyTorch + Hugging Face Transformers  
- **Compute:** NVIDIA A6000 GPU (32 hours total training)

---

## 📚 Dataset and Tokenization

- **Languages and Distribution:**
  - English – 50%  
  - Telugu – 40%  
  - Sindhi – 10%

- **Total Tokens:** ~3 billion  
- **Tokenizer:** Byte-Pair Encoding (BPE) using the Hugging Face `tokenizers` library  
- **Data Sources:**
  - [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
  - [ai4bharat/sangraha](https://huggingface.co/datasets/ai4bharat/sangraha)

---

## 🧩 Training Setup

- **Optimizer:** AdamW  
- **Learning Rate:** `5e-5` (pretraining), `2e-5` (fine-tuning)  
- **Batch Size:** 32 (with gradient accumulation)  
- **Precision:** FP16/BF16 (mixed precision)  
- **Loss Objective:** Causal Language Modeling (CLM)  
- **Checkpoints:** Saved every 5000 steps  
- **Training Duration:** 32 hours on a single NVIDIA A6000 GPU  

---

## 🧭 Fine-Tuning Tasks

1. **Headlines Generation:**  
   Finetuned using multilingual news headline data to enhance contextual generation.

2. **Factoid Question Answering:**  
   Finetuned using Q/A-style datasets for factual reasoning and multilingual understanding.

> All fine-tuning data was formatted into *instruction–response* templates to simulate dialogue-based reasoning.

---

## 📊 Evaluation

- **Metrics Used:**
  - Pretraining → *Perplexity*
  - Fine-tuning → *Accuracy* and *Qualitative Reasoning*

- **Validation Perplexity:** ≈ 15.2  
- **Key Observations:**
  - Strong multilingual grounding (English slightly dominant)
  - Telugu transliteration errors
  - Occasional reasoning failures in multi-step inference chains

---

## 🚧 Challenges

- Balancing multilingual representation during training  
- Limited compute and memory constraints  
- Preventing catastrophic forgetting in fine-tuning  
- Training halted after 32 hours due to compute limits  

---

## 🔮 Future Work

- Scale model size to 500M–1B parameters  
- Add instruction tuning and RLHF for alignment  
- Evaluate on multilingual benchmarks (XTREME, BIG-bench)  
- Use LoRA/adapters for efficient fine-tuning  
- Improve reasoning depth and multilingual fairness  
- Address transliteration and synonym-based errors  

---

## 🏁 Conclusion

This project successfully demonstrated a complete multilingual language modeling pipeline:
- Built and trained a 125M parameter Transformer model  
- Created a custom multilingual BPE tokenizer  
- Finetuned the model for reasoning and factual tasks  
- Achieved promising results despite resource constraints  

---

## 📄 Data


DATA : [Click](https://drive.google.com/drive/folders/1p2PKZNmmvHxhypTUvVlFfd-tI08hXoj5?usp=sharing)
