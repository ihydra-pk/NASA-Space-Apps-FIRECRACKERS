# FireLens: Flame in Freefall

**A RAG assistant that answers fire-safety questions from NASA's microgravity combustion experiments, with a cited source for every claim.**

NASA Space Apps hackathon · team FIRECRACKERS (5 people)

Ask something like *"What causes cool flame extinction in microgravity?"*. FireLens searches 16 NASA experiments (122 reports, test plans and slide decks), answers from them with citations, and matches the test conditions you name (fuel, oxygen, pressure, air flow) against NASA's recorded test runs. If the documents don't cover the question, it says "insufficient evidence" instead of guessing.

**Stack:** Python, RAG, Qwen3-Embedding-4B, SQLite vector index, BM25 hybrid search, FastAPI, pytest

## How it works

```
NASA PSI documents ─► ingestion ─► chunking ─► embeddings ─► SQLite vector index
   (16 experiments)                (4,103 chunks)  (Qwen3-4B)   (vectors + BM25)
                                                                      │
question ─► LLM router (extracts test conditions, extra queries) ─► retrieval ─► answer + checked citations ─► FastAPI + web UI
```

The code checks every citation against the passages it retrieved and rejects any the model made up.

## My part

I built the RAG pipeline: document ingestion and chunking, Qwen3-Embedding-4B embeddings and the SQLite vector index (`src/ingestion`, `src/chunking`, `src/embeddings`, `src/vectorstore`). I also set up the project. Hybrid search, the question router, the answer backend and the web UI were team work. We built it with Claude Code and OpenCode.

## Run it

All documents, chunks and embeddings are committed. Answering questions needs a key for an OpenAI-compatible model gateway.

```bash
python -m pip install -r requirements.txt
python -m pytest -q          # ~200 tests, no network needed
```

Building the search index and starting the server: [Run.md](Run.md). Architecture and design rules: [CLAUDE.md](CLAUDE.md).

Data: [NASA Physical Sciences Informatics](https://psi.nasa.gov/)
