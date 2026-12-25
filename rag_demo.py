"""Why RAG? — LLM Alone vs. LLM + Your Document.

Uses Hugging Face `transformers` with `Qwen/Qwen2.5-1.5B-Instruct` to show:
1. Private data failure: LLM guesses or fails on unseen college handbook info.
2. Outdated knowledge: LLM knows old facts (2023 Cricket World Cup) but not
   yesterday's news.
3. Grounded generation: Pasting the right paragraph into the prompt makes the
   LLM answer accurately. RAG automates this "paste step".
"""

from __future__ import annotations

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

HANDBOOK_DOC = (
    "XYZ College CoE Handbook: the CoE meets every Friday at 4 PM in Lab 3. "
    "The coordinator is Prof. Rao. Membership fee is Rs 200. "
    "The annual hackathon is on 14 March."
)

PRIVATE_QUESTIONS = [
    "When does the CoE meet?",
    "What is the membership fee?",
]

KNOWLEDGE_QUESTIONS = [
    ("Old knowledge", "Who won the 2023 Cricket World Cup?"),
    ("New knowledge", "What happened in the news yesterday?"),
]


def load_model(model_name: str = MODEL_NAME) -> tuple[AutoTokenizer, AutoModelForCausalLM, str]:
    """Load tokenizer and model, using GPU (float16) if available else CPU (float32)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {model_name} on {device.upper()} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if device == "cpu":
        model.to(device)
    model.eval()
    return tokenizer, model, device


def ask_llm(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    device: str,
    prompt: str,
    max_new_tokens: int = 80,
) -> str:
    """Generate a concise reply from Qwen2.5-1.5B-Instruct."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    output_ids = generated_ids[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip()


def main() -> None:
    tokenizer, model, device = load_model()

    # Part 1: Private questions — LLM alone vs LLM + Document
    print("\n" + "=" * 72)
    print("PART 1: PRIVATE DATA — LLM ALONE vs. LLM + HANDBOOK PARAGRAPH")
    print("=" * 72)
    comparison_rows = []
    for question in PRIVATE_QUESTIONS:
        answer_alone = ask_llm(tokenizer, model, device, question)

        grounded_prompt = (
            f"Answer using only this document: {HANDBOOK_DOC}\n\n"
            f"Question: {question}"
        )
        answer_with_doc = ask_llm(tokenizer, model, device, grounded_prompt)

        comparison_rows.append(
            {
                "Question": question,
                "LLM Alone (Before)": answer_alone,
                "LLM + Document (After)": answer_with_doc,
            }
        )

        print(f"\nQ: {question}")
        print(f"  [Before - LLM alone]      {answer_alone}")
        print(f"  [After  - LLM + document] {answer_with_doc}")

    # Part 2: Old vs. New knowledge
    print("\n" + "=" * 72)
    print("PART 2: KNOWLEDGE CUTOFF — OLD vs. NEW KNOWLEDGE")
    print("=" * 72)
    for label, question in KNOWLEDGE_QUESTIONS:
        answer = ask_llm(tokenizer, model, device, question)
        print(f"\n[{label}] Q: {question}")
        print(f"  LLM Answer: {answer}")

    # Summary table
    print("\n" + "=" * 72)
    print("BEFORE / AFTER SUMMARY TABLE")
    print("=" * 72)
    print(pd.DataFrame(comparison_rows).to_string(index=False))

    print("\n" + "-" * 72)
    print("KEY TAKEAWAY: RAG automates this paste step — retrieve, then generate.")
    print("-" * 72)


if __name__ == "__main__":
    main()
