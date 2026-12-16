# FireLens: Flame in Freefall

**A RAG assistant that answers fire-safety questions from NASA's microgravity combustion experiments and cites the documents it used.**

Built at the NASA Space Apps hackathon by team FIRECRACKERS (5 people).

NASA has run combustion experiments on the International Space Station for years. The results are spread over hundreds of reports, test plans, slide decks and data tables in NASA's Physical Sciences Informatics (PSI) repository. FireLens lets you ask a question in plain English, for example *"What causes cool flame extinction in microgravity?"*. It answers from those documents, cites every claim, and checks your test conditions (fuel, oxygen, pressure, air flow) against NASA's recorded test runs.

**Stack:** Python, RAG, Qwen3-Embedding-4B, SQLite vector index, BM25 hybrid search, FastAPI, pytest, Render

## What it does

- **Answers with sources.** Every finding cites the passages it came from. The model never writes the citations: the code checks each one against the retrieved passages, rejects any it didn't supply, and gives the model one chance to repair the answer.
- **Says when it doesn't know.** If nothing relevant is retrieved, the model isn't called and the answer is "insufficient evidence".
- **Keeps NASA results apart from general science.** A finding is marked as stated in a NASA document or as reasoned from several of them. Textbook background goes in a separate, labelled section.
- **Matches test conditions.** Type "methanol droplet at 21% oxygen" and it finds the closest recorded test runs. Data that NASA didn't record stays empty, never filled in.

## How it works

```
NASA PSI repository  (16 experiments, 122 PDF and DOCX files)
   │  psi_download.py      download reports, test plans, slides, data tables
   ▼
ingestion   → text per PDF page / per DOCX
chunking    → 4,103 chunks (800 tokens, 120 overlap)
embeddings  → Qwen3-Embedding-4B, 2,560 dimensions
vectorstore → SQLite index, cosine + BM25 search, reciprocal rank fusion
   ▼
explore     → an LLM router reads the question, extracts test conditions,
              writes 2–4 extra search queries
            → retrieval + structured test data + grounded answer
   ▼
api         → FastAPI + single-page web UI
```

Each stage reads only the previous stage's output files, so you can rerun or replace any stage on its own. Hybrid search (vectors plus keyword search) matters for this data: questions name test numbers, acronyms and formulae that embeddings alone match badly.

## My part

I built the RAG pipeline and set up the project:

- document ingestion and chunking (`src/ingestion`, `src/chunking`)
- Qwen3-Embedding-4B embeddings (`src/embeddings`)
- the SQLite vector index (`src/vectorstore`)
- the project setup: repository, structure and `CLAUDE.md`

Hybrid search, the question router, the answer backend and the web UI were team work. We built it with Claude Code and OpenCode.

## Repository layout

| Path | What's in it |
|---|---|
| `src/ingestion`, `src/chunking`, `src/embeddings`, `src/vectorstore` | the retrieval pipeline (each folder has its own README) |
| `src/rag`, `src/llm`, `src/explore` | context building, grounded answers, citation checks, the question router |
| `src/experimental_data` | structured NASA test records and condition matching |
| `src/api`, `index.html` | FastAPI server and web UI |
| `src/evaluation` | benchmark questions for retrieval and answers |
| `tests/`, `src/*/tests/` | about 200 pytest tests, none of which call the network |
| `data/` | NASA documents and every pipeline output (chunks, embeddings) |

## Run it

The documents, chunks and embeddings are all committed, so nothing has to be downloaded or embedded again. Answering questions needs a key for an OpenAI-compatible model gateway.

```bash
python -m pip install -r requirements.txt
python -m pytest -q          # run the tests
```

Then follow [Run.md](Run.md) to build the search index (about 15 seconds) and start the server. [CLAUDE.md](CLAUDE.md) explains the architecture and design rules in detail.

Source data: [NASA Physical Sciences Informatics](https://psi.nasa.gov/).
