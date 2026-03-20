"""
A demo of reranking and generation

https://huggingface.co/BAAI/bge-reranker-v2-m3
https://huggingface.co/Qwen/Qwen3.5-2B

wishlist
- automatically adjust parameters based on the model capabilities (e.g. max tokens, batch size)

"""

import gc
import os
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

alt_HF_HOME = os.path.expanduser("~/icloud/huggingface")
if not os.path.exists(alt_HF_HOME):
    print(f"Using alternative HF_HOME location: {alt_HF_HOME}")
    os.environ["HF_HOME"] = alt_HF_HOME

# Models and parameters. README for alternatives for Apple Silicon devices
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3" #
GENERATOR_MODEL =  "Qwen/Qwen3.5-0.8B" # "Qwen/Qwen3.5-2B" 

DATA_DIR = Path("data/federalist")
DEFAULT_QUERY = "why did Madison oppose a parliamentary system?"

TOP_K = 10 #docs returned from reranking
RERANKER_MAX_LEN         = 512 #max tokens for reranker input (query + doc), adjust based on model limits and typical doc length
GENERATOR_MAX_CTX        = 6144 #max tokens for generator context, adjust based on model limits
GENERATOR_MAX_NEW_TOKENS = 512 #max tokens to generate, adjust based on model limits and desired response length
DOC_TRUNCATE_CHARS       = 30000  # chars kept per document when building context

def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_documents(data_dir: Path) -> dict[str, str]:
    return {p.stem: p.read_text() for p in sorted(data_dir.glob("*.txt"))}


def rerank(query: str, docs: dict[str, str]) -> list[tuple[float, str, str]]:
    """Return docs sorted by relevance score (highest first)."""
    print(f"Loading reranker ({RERANKER_MODEL})...")
    tokenizer = AutoTokenizer.from_pretrained(RERANKER_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(RERANKER_MODEL)
    model.eval()

    names = list(docs.keys())
    texts = list(docs.values())
    pairs = [[query, t] for t in texts]

    scores: list[float] = []
    batch_size = 8
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=RERANKER_MAX_LEN,
            )
            batch_scores = model(**inputs, return_dict=True).logits.view(-1).float()
            scores.extend(batch_scores.tolist())
            print(f"  scored {min(i + batch_size, len(pairs))}/{len(pairs)}", end="\r")

    print()

    # Free reranker memory before loading the generator
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ranked = sorted(zip(scores, names, texts), reverse=True)
    return ranked


def build_context(ranked: list[tuple[float, str, str]], top_k: int) -> str:
    """
    Build a context string for the generator from the top-ranked documents.
    """
    parts = []
    for _, name, text in ranked[:top_k]:
        parts.append(f"[{name}]\n{text[:DOC_TRUNCATE_CHARS]}")
    return "\n\n---\n\n".join(parts)


def generate(query: str, context: str) -> str:
    """
    Generate a response to the query based on the provided context.
    """
    device = get_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    print(f"Loading generator ({GENERATOR_MODEL}) on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
    model = AutoModelForCausalLM.from_pretrained(GENERATOR_MODEL, torch_dtype=dtype)
    model.to(device)
    model.eval()

    user_content = (
        f"Answer the query: \n\n <query> {query} </query>" +
        f"Base your answer on the provided context: \n\n <context> {context} </context>"
    )

    # Use chat template when available, otherwise fall back to raw prompt.
    # Qwen3 models: prepend /no_think system message and pass enable_thinking=False
    # to suppress the thinking/reasoning block.
    if tokenizer.chat_template:
        messages = [
            {"role": "system", "content": "/no_think"},
            {"role": "user", "content": user_content},
        ]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
    else:
        prompt = f"{user_content}\n\nAnswer:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=GENERATOR_MAX_CTX,
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=GENERATOR_MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.15,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main():
    print(f"Loading documents from {DATA_DIR}...")
    docs = load_documents(DATA_DIR)
    print(f"Loaded {len(docs)} documents.")

    raw = input(f"\nQuery [{DEFAULT_QUERY}]: ").strip()
    query = raw or DEFAULT_QUERY
    print()

    print("Reranking...")
    ranked = rerank(query, docs)

    print(f"\nTop {TOP_K} documents:")
    for score, name, _ in ranked[:TOP_K]:
        print(f"  {name}  {score:+.4f}")

    context = build_context(ranked, TOP_K)

    print()
    response = generate(query, context)

    print("\n" + "=" * 60)
    print("Response:")
    print("=" * 60)
    print(response)


if __name__ == "__main__":
    main()
