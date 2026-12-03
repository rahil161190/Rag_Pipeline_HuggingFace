<div align="center">

<img src="assets/banner.svg" alt="RAG Pipeline" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Datasets%20%7C%20Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![ChromaDB](https://img.shields.io/badge/ChromaDB-HNSW-6C5CE7?style=for-the-badge)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Demo-F97316?style=for-the-badge)

**Ask a question about the Hugging Face docs. Get an answer that cites its sources, or an honest "I don't know".**

[🎥 Demo](#demo) · [🗺️ Big picture](#big-picture) · [🎬 Life of a query](#life-of-a-query) · [🧩 Component map](#component-map) · [📖 Concepts](#concepts) · [🚀 Run it](#run-it)

</div>

---

## ⚡ At a glance

| 📚 Knowledge base | ✂️ Chunks | 🧬 Vector size | 🔎 Retrieval | 💬 Answers |
|:---:|:---:|:---:|:---:|:---:|
| **2,647** HF doc pages | **33,769** token chunks | **384-d** (MiniLM) · **768-d** (BGE) | **20 → 3–5** two-stage | **Grounded**, temp 0 |

> **The idea in one breath:** a plain LLM guesses. This pipeline first *finds* the right passages in the Hugging Face documentation, *re-checks* them with a second, more careful model, and only then lets the LLM answer, **using nothing but those passages**.

---

<a name="demo"></a>
## 🎥 Demo

<div align="center">

<a href="https://github.com/rahil161190/Rag_Pipeline_HuggingFace/blob/main/demo.mp4">
  <img src="assets/demo.gif" alt="Live demo: asking a question in the Gradio app and getting a grounded answer with sources" width="860"/>
</a>

**▶ Click the preview to watch the full 90-second demo** · [🌐 Demo page](https://rahil161190.github.io/Rag_Pipeline_HuggingFace/)

<sub>The preview above is sped up 5×. It shows the Gradio app: type a question, pick the number of sources, get the retrieved documents with relevance scores and a grounded answer.</sub>

</div>

---

<a name="big-picture"></a>
## 🗺️ The big picture

The system has two lives: an **offline** one (build the searchable knowledge base once) and an **online** one (runs on every question).

<div align="center">

<img src="assets/workflow.png" alt="RAG pipeline workflow: offline indexing and online query answering" width="780"/>

</div>

---

<a name="life-of-a-query"></a>
## 🎬 Life of a query

Exactly what is invoked, in order, when someone types a question into the app:

<div align="center">

<img src="assets/query_sequence.png" alt="Sequence of calls for one question" width="900"/>

</div>

### 🛡️ It says "I don't know" instead of making things up

A real run from the notebook, asking something the docs can't answer:

| | |
|---|---|
| **Question** | *What is the weather in San Francisco?* |
| **Cross-encoder relevance** | about **−11**, far below any real match |
| **Answer** | *"The documents do not contain information about the weather in San Francisco."* |

The generator is told to use **only** the retrieved documents, to refuse when they are insufficient, and to never fill gaps from its own training data.

---

<a name="component-map"></a>
## 🧩 Component map

| # | Stage | Concept | Tool / model | Key settings | Why it exists |
|:-:|---|---|---|---|---|
| 1 | **Data** | Source corpus | 🤗 `m-ric/huggingface_doc` | 2,647 docs · fields `text`, `source` | Real, technical, easy to verify |
| 2 | **Chunking** | Fixed-size token chunks | `chonkie` `TokenChunker` + GPT-2 tokenizer | 256 tokens · 32 overlap | Fits embedding limits; overlap keeps context across cuts |
| 3 | **Embedding (baseline)** | Bi-encoder | `all-MiniLM-L6-v2` | 384-d | Fast, light, strong for semantic search |
| 4 | **Embedding (advanced)** | Bi-encoder | `BAAI/bge-base-en-v1.5` via LangChain | 768-d | Stronger retrieval quality |
| 5 | **Vector DB** | ANN search | ChromaDB | **HNSW**, batches of 5,000, metadata filters | Sub-linear search instead of brute force |
| 6 | **Query rewrite** | **HyDE** | Gemini 2.5 Flash | temp 0.7 · 1,024 max tokens | Bridges short questions and long documentation |
| 7 | **Stage 1** | Candidate retrieval | Bi-encoder + HNSW | `k_initial = 20` | Cheap and wide: don't miss good chunks |
| 8 | **Stage 2** | **Cross-encoder rerank** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `k_final = 5` (demo uses 3) | Expensive and precise: pick the best few |
| 9 | **Generation** | Grounded answering | Gemini 2.5 Flash | temp 0.0 · 500 max tokens · 5 strict rules | Faithful answers, no hallucination |
| 10 | **Serving** | Interactive demo | Gradio | HyDE toggle · 1–5 sources slider | Anyone can try it without code |

---

<a name="concepts"></a>
## 📖 Concepts in plain English

<details>
<summary><b>✂️ Chunking</b>: why documents are cut up</summary>
<br/>

Whole pages are too long to embed or to hand to an LLM. The pipeline cuts each page into **256-token** pieces with a **32-token overlap**, so a sentence cut at a boundary still appears whole in the next chunk. 2,647 docs became **33,769 chunks**. The notebook also visualises chunk boundaries with Chonkie's `Visualizer`.
</details>

<details>
<summary><b>🧬 Embeddings and bi-encoders</b>: turning meaning into numbers</summary>
<br/>

A bi-encoder model maps text to a vector so that **similar meaning means nearby vectors**. Queries and chunks are encoded **independently**, so every chunk is embedded once, ahead of time. That is what makes search fast. The trade-off is that the model never sees query and chunk together, which is why a second stage exists.
</details>

<details>
<summary><b>🗄️ Vector database and HNSW</b>: finding neighbours without checking everything</summary>
<br/>

Comparing a query to every vector is brute force and gets slow at scale. ChromaDB builds an **HNSW** (Hierarchical Navigable Small World) graph index, which finds approximate nearest neighbours in roughly logarithmic time. Each chunk can also carry **metadata**, enabling filtered search such as `where={"chunk_index": {"$gte": 50}}`.
</details>

<details>
<summary><b>📝 HyDE (Hypothetical Document Embeddings)</b>: search with an answer, not a question</summary>
<br/>

Users ask *"How do I load a pretrained model?"*, but the docs say *"The `from_pretrained()` method downloads the configuration and weights…"*. Different style, different vocabulary, so the vectors can drift apart.

**HyDE** asks an LLM to first write a *fake* documentation-style answer, then embeds **that** and searches with it. The fake answer may be wrong in details; it only needs to *sound like the docs* so it lands near the real passages. It is a toggle in the app, so you can compare results with it on and off.
</details>

<details>
<summary><b>🎯 Two-stage retrieval and the cross-encoder reranker</b>: fast first, careful second</summary>
<br/>

| | Stage 1: bi-encoder | Stage 2: cross-encoder |
|---|---|---|
| Reads | query and chunk **separately** | query and chunk **together** |
| Speed | very fast (pre-computed) | slower (one pass per pair) |
| Runs on | the whole index | only the 20 candidates |
| Job | high **recall**: don't miss anything | high **precision**: pick the best |

The cross-encoder scores every `(question, chunk)` pair with full attention between the two, then keeps the top 3–5. You get the speed of a bi-encoder and most of the accuracy of a cross-encoder.
</details>

<details>
<summary><b>💬 Grounded generation</b>: the LLM is on a leash</summary>
<br/>

The prompt contains the top chunks with their relevance scores plus five hard rules: use only the provided documents, refuse if they are insufficient, never use training knowledge, make no inferences beyond the text, and never fill gaps. Temperature is **0.0** for strict, repeatable adherence.
</details>

---

## 🧪 Status and scope

| Stage | Status | Detail |
|---|:-:|---|
| Chunking + MiniLM embeddings + ChromaDB | ✅ | Full corpus: all **33,769** chunks indexed |
| Metadata-filtered search | ✅ | Demonstrated in the notebook |
| HyDE, two-stage retrieval, cross-encoder rerank | ✅ | Working end to end |
| Grounded generation + Gradio app | ✅ | HyDE toggle, adjustable sources |
| Advanced stage index | 🟡 | Currently demonstrated on a **200-chunk sample** with BGE embeddings, not the full corpus |
| Quantitative retrieval evaluation | ⏳ | Not yet measured, see roadmap |

---

## 🧱 Tech stack

`Python 3.12` · `datasets` · `tokenizers` · `chonkie` · `sentence-transformers` · `langchain` · `langchain-huggingface` · `chromadb` · `google-generativeai` · `gradio`

---

<a name="run-it"></a>
## 🚀 Run it

```bash
pip install datasets chonkie[viz] sentence-transformers chromadb \
            langchain langchain-community langchain-huggingface \
            google-generativeai gradio
export GEMINI_API_KEY="your-key"     # free tier works
jupyter notebook "RAG Pipeline HuggingFace.ipynb"
```

Run the notebook top to bottom. The last cell launches the Gradio app.

---

## 🛣️ Roadmap

- [ ] Index the **full 33,769 chunks** with BGE embeddings for the advanced pipeline
- [ ] Measure retrieval quality: **precision@k, recall@k, MRR@k** on a labelled question set
- [ ] Measure generation quality with **RAGAS** (faithfulness, answer relevancy, context precision and recall)
- [ ] Compare standard search vs **HyDE** vs HyDE + rerank on those metrics
- [ ] Add **hybrid search** (BM25 + vectors) and LangChain agent workflows
