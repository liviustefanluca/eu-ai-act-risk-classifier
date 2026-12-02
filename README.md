# EU AI Act high-risk classifier

An agent that assesses whether an AI use case is **prohibited, high-risk or neither** under the EU AI Act
(Regulation (EU) 2024/1689). It cites the provision behind every step and leaves the decision to a person.
Decision support, not legal advice.

**Live demo, no sign-in:**
- Swagger UI: https://liviustefanluca.cloud/modulos/api/docs. Call `POST /v1/demo/sandboxes`, then send the
  `X-Sandbox-Id` header, plus `X-Demo-User` (`ana`, `ben`, `cleo` or `assistant`).
- MCP for Claude: `claude mcp add --transport http ai-act https://liviustefanluca.cloud/modulos/mcp`, then ask Claude
  to run the `classify_walkthrough` prompt.

## How it decides
- **The legal order is code.** Art. 2 scope, then Art. 5, then Art. 6(1) with Annex I, then Art. 6(2) with
  Annex III, then the Art. 6(3) exceptions (profiling blocks them), then Art. 50. See `classifier/policy.py`.
- **The model only answers questions.** [Jev](https://vercel.com/ai-gateway) answers 48 typed yes/no questions in
  one call, each with a probability. Each question maps to a fixed corpus entry (`legal/ai_act.yaml`), so the model
  can't invent a citation.
- **Conservative thresholds** (`policy.yaml`):
  - Triggers count as yes at p ≥ 0.6 and as no at p ≤ 0.15.
  - Exceptions are claimed only at p ≥ 0.85.
  - Doubt that could make the outcome stricter sends the case to `needs_legal_review`.
- **People decide.** A reviewer confirms or overrides every classification. Downgrades need a second person
  (four-eyes), and agents can't review. Every action goes into a hash-chained audit trail.

## Evaluation (20-case golden set, live Jev run)
Recall on prohibited and high-risk cases is 1.00, precision 1.00, abstention 0.15, citation hit rate 0.94. Each case
costs $0.0003, with p50 latency of 401 ms. Labels are v0 and still need counsel review. See `evals/README.md`.

## Layout
| Path | What |
|---|---|
| `classifier/types.py`, `ports.py`, `question_ids.py` | Shared contracts |
| `legal/ai_act.yaml`, `classifier/questions.py` | Legal corpus and question wording |
| `classifier/policy.py`, `engine.py`, `jev.py` | Decision logic, engine, Jev client |
| `classifier/service.py`, `db.py`, `audit.py`, `demo.py`, `auth.py` | Workflow, storage, audit, sandboxes, auth |
| `classifier/api.py`, `mcp_server.py`, `app.py` | REST and MCP adapters, ASGI app |
| `evals/` | Golden set, eval runner, threshold sweep |
| `deploy/` | Docker, nginx, deploy scripts |
| `docs/REVIEW_LOG.md` | What each coding agent wrote and what I changed |

## Run it
```bash
make install
make check      # ruff, strict pyright, tests with coverage, eval gate on recorded answers
make run        # demo mode on http://127.0.0.1:8791/modulos/api/docs (needs AI_GATEWAY_API_KEY in .env)
make eval-live  # re-run the golden set against Jev
```
