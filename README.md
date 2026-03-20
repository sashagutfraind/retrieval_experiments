# Rerankers

Experiments in retrieval: RAG, deep semantic search, reranking, generation, RAG, GraphRAG. Uses the Federalist Papers as a test corpus.

## How it works

1. **Download** the Federalist Papers from Project Gutenberg, split into one file per essay
2. **Rerank** all essays against a user query using [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
3. **Generate** an answer from the top-10 essays using [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sashagutfraind/retrieval_experiments
cd retrieval_experiments
uv sync
```

## Usage

**1. Download the dataset**

```bash
uv run download_federalist.py
```

This fetches the Federalist Papers from Project Gutenberg and writes one `.txt` file per essay to `data/federalist/`.

**2. Run the RAG pipeline**

```bash
uv run reranker_v2.py
```

You will be prompted for a query (press Enter to use the default):

```
Query [why did Madison oppose a parliamentary system?]:
```

The script reranks all 85 essays, prints the top-10 by score, then streams a generated answer.

## Scripts

| File | Description |
|------|-------------|
| `reranker_v2.py` | Mini RAG pipeline: load corpus → reranker → generate |
| `download_federalist.py` | Downloads and splits the Federalist Papers into `data/federalist/` |

## Apple Silicon

For faster inference on Apple Silicon, consider MLX-based alternatives, e.g.:

| Stage | Model |
|-------|-------|
| Reranking | [mlx-community/bge-m3-mlx-8bit](https://huggingface.co/mlx-community/bge-m3-mlx-8bit) |
| Reranking | [mlx-community/Qwen3-VL-Reranker-2B-8bit](https://huggingface.co/mlx-community/Qwen3-VL-Reranker-2B-8bit) |
| Generation | [mlx-community/Qwen3.5-27B-8bit](https://huggingface.co/mlx-community/Qwen3.5-27B-8bit) |
