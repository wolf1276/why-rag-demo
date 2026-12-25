# Why RAG? — LLM Alone vs. LLM + Your Document

A short, hands-on demo using `Qwen/Qwen2.5-1.5B-Instruct` via Hugging Face `transformers` that illustrates **the exact problem RAG (Retrieval-Augmented Generation) solves**.

No vector database is used — the document paragraph is pasted straight into the prompt so you can clearly see the before/after difference.

> **One-line idea:** *Retrieve, then generate.* **RAG automates this paste step.**

## Make-up Document

```text
XYZ College CoE Handbook: the CoE meets every Friday at 4 PM in Lab 3.
The coordinator is Prof. Rao. Membership fee is Rs 200.
The annual hackathon is on 14 March.
```

## Questions Tested

- **Q1 (Private data):** `When does the CoE meet?`
- **Q2 (Private data):** `What is the membership fee?`
- **Q3a (Old knowledge):** `Who won the 2023 Cricket World Cup?`
- **Q3b (New knowledge):** `What happened in the news yesterday?`

## 3 Problems RAG Fixes (Slide Summary)

| Problem | What Goes Wrong Without RAG | How RAG Fixes It |
| --- | --- | --- |
| **1. Private Data** | The LLM has never seen your internal handbooks, notes, or PDFs | Retrieves the relevant snippet and injects it into the prompt |
| **2. Outdated Knowledge** | Weights are frozen at training cutoff (knows 2023 World Cup, not yesterday's news) | Retrieves fresh, up-to-date documents at query time |
| **3. Hallucination** | Without grounding, the LLM confidently guesses wrong answers | Constrains the LLM to *"answer using only this document"* |

## Setup & Run

```bash
pip install -r requirements.txt
python rag_demo.py
```

- Runs on **CPU** automatically (or **GPU** with `float16` if CUDA is available).
- First run downloads `Qwen/Qwen2.5-1.5B-Instruct` from Hugging Face.
