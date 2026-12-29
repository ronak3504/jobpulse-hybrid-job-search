# JobPulse

Hybrid semantic job search with a stateful LLM agent. BM25 and MiniLM/FAISS rankings are fused with weighted Reciprocal Rank Fusion. The agent remembers your preferences across turns, and it backs every match with quotes checked against the posting.

It runs offline with no API key: the default LLM is a deterministic stub, and embeddings fall back to feature hashing if MiniLM cannot load.

## Quick start

Needs Python 3.11+.

```bash
make install          # core dependencies, enough for tests and offline mode
make install-minilm   # optional: adds CPU torch and sentence-transformers
make run              # http://localhost:8000
```

The first start generates 10,000 synthetic postings and builds the index. With MiniLM on CPU that took about 2.5 minutes on the test machine; later starts use the cache in `.cache/` and take a few seconds. For an instant start, use `EMBEDDING_PROVIDER=local-hash make run`.

## Architecture

```mermaid
flowchart LR
  UI[web/ single page] --> API[FastAPI]
  API -->|/chat| Agent
  Agent <--> LLM[stub, local or OpenAI-compatible]
  Agent <--> Memory[session memory]
  Agent -->|search_jobs tool| Engine
  API -->|/search| Engine
  subgraph Engine[Hybrid engine]
    F[metadata filters] --> B[BM25] --> R[weighted RRF]
    F --> D[embedding + FAISS] --> R
    R --> X[repost dedup]
  end
```

| Path | Contents |
|---|---|
| `src/retrieval/` | Posting generator, BM25, embeddings, FAISS index, fusion, engine |
| `src/agent/` | Schemas, session memory, providers, tool loop, grounding checks |
| `src/api/` | FastAPI app and request/response schemas |
| `src/eval/` | Frozen-set harness, metrics, latency benchmark |
| `web/` | HTML, CSS and JavaScript, no build step |
| `data/` | Frozen fixtures and labels; the 10k corpus is generated |

How the main parts behave:

- **Filters** run before ranking, inside FAISS as well, so a narrow filter still fills the candidate pool. The salary filter keeps postings whose band reaches the requested figure.
- **Fusion** scores a posting as the sum of `weight / (k + rank)` over both rankers. Set `BM25_WEIGHT`, `DENSE_WEIGHT` and `RRF_K`, or override them per `/search` request.
- **Deduplication** merges postings with the same normalised title, company and location, and at least 80% shared description words.
- **Agent** calls `update_preferences`, then `search_jobs`, then returns structured JSON. Location, remote and salary become hard filters. Roles and skills only influence ranking.
- **Validation** uses strict Pydantic v2 models. An invalid final answer gets one retry, then a template answer. A failed turn leaves the session unchanged.
- **Grounding** drops unknown job ids and quotes that are not in the posting. If no quote survives, the reasoning is replaced too.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Corpus size and active providers |
| `POST /search` | Hybrid search with per-ranker rank and score, and stage latency |
| `POST /chat` | One agent turn; pass `session_id` to continue a conversation |
| `GET`, `DELETE /sessions/{session_id}` | Read or delete session memory |
| `GET /eval/latest` | Latest evaluation report |
| `POST /eval/run` | Run the frozen set, optionally `{"limit": 10}` |
| `GET /`, `GET /ui` | Web interface |

```bash
curl -s localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "kafka pipelines", "filters": {"locations": ["Germany"], "remote": true}}'
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "Remote data engineer in Germany with Spark, at least $90k"}'
```

Interactive docs are at `/docs`.

## Providers

| Variable | Default | Notes |
|---|---|---|
| `EMBEDDING_PROVIDER` | `minilm` (`local-hash` in Docker) | `/health` reports when the fallback is in use |
| `LLM_PROVIDER` | `stub` | `stub`, `local` or `openai` |
| `LLM_MODEL` | `llama3.1` or `gpt-4o-mini` | For `local` and `openai` respectively |
| `LLM_BASE_URL` | `http://localhost:11434/v1` for `local` | Any OpenAI-compatible server |
| `OPENAI_API_KEY` | none | Required only for `openai` |

With `local` or `openai`, `POST /eval/run` and `make eval` also call that model: at least two requests per agent turn, 45 turns for the full set.

## Evaluation

`make eval` runs 40 handwritten queries against 2,000 frozen postings and writes JSON to `results/`. Labels come from structured attributes of the postings (role, place, duty, skills, salary), not from any retriever's output. Checksums in `data/eval/manifest.json` guard the files.

Measured on a 16-thread CPU with the stub LLM:

| Ranker | MiniLM Recall@5 | MiniLM MRR | local-hash Recall@5 | local-hash MRR |
|---|---|---|---|---|
| BM25 only | 0.523 | 0.615 | 0.523 | 0.615 |
| Dense only | 0.435 | 0.567 | 0.434 | 0.656 |
| **Hybrid (RRF)** | **0.597** | **0.753** | 0.524 | 0.664 |
| Agent (hybrid + extracted filters) | 0.763 | 0.843 | 0.638 | 0.746 |

Hybrid by query type, with MiniLM:

| | keyword | skills | paraphrase | synonym | constraint | multi-turn |
|---|---|---|---|---|---|---|
| Recall@5 | 0.804 | 0.933 | 0.583 | 0.317 | 0.537 | 0.200 |

The JSON schema compliance and grounding rates are both 100% over 45 agent turns. **That is expected with the stub**, which builds its output from the schemas. The rates only say something about model quality with a real LLM, and none has been evaluated yet.

Search latency over 10,000 postings (400 searches, `make benchmark`):

| | BM25 p50 | Embedding p50 | FAISS p50 | Fusion p50 | Total p50 | Total p95 |
|---|---|---|---|---|---|---|
| MiniLM | 0.38 ms | 11.4 ms | 1.12 ms | 1.07 ms | 14.0 ms | 16.7 ms |
| local-hash | 0.36 ms | 0.13 ms | 1.12 ms | 0.81 ms | 2.4 ms | 2.8 ms |

Definitions:

- **Recall@5** is the number of distinct relevant postings in the top 5, divided by min(5, number relevant). Reposts count once.
- **MRR** looks at the top 10.
- **Compliance** is the share of agent turns in which every raw model payload validated on the first attempt.

### Limitations

- Postings are synthetic and templated, so these scores do not predict quality on real listings.
- The stub's parser shares its role, skill and place vocabulary with the generator. That flatters the agent row.
- Role is a soft signal. When few postings match the role and place, other roles in that place fill the list.
- Salaries are annual USD. The stub ignores amounts in other currencies.
- Grounding verifies quotes, not every sentence of a real model's free-text reasoning.
- Sessions live in one process, expire after an hour idle, and there is no authentication. Run a single worker, and add authentication before exposing it.

## Docker

```bash
make docker-build     # offline image: local-hash embeddings and the stub
make docker-run
docker compose up --build
```

For MiniLM, with the weights baked into the image:

```bash
INSTALL_MINILM=1 EMBEDDING_PROVIDER=minilm docker compose up --build
```

To reach a model server on the host, set `LLM_PROVIDER=local` and `LLM_BASE_URL=http://host.docker.internal:11434/v1`.

## Development

```bash
make test
make lint
make data                                 # regenerate the 10k corpus
.venv/bin/python -m scripts.build_eval_set   # rebuild the frozen set; changes the benchmark
```

Tests need no network or API key. One test uses real MiniLM and is skipped if the weights are not cached.

## License

MIT, see [LICENSE](LICENSE).
