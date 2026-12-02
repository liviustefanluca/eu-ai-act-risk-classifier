# AGENTS.md: rules for anyone (human or agent) writing code here

## What this is
An agent that assesses whether an AI use case is prohibited or high-risk under the EU AI Act
(Regulation (EU) 2024/1689), with fixed legal citations, a conservative uncertainty policy and
human review. Jev (`typesafe-ai/jev` via the Vercel AI Gateway) answers typed yes/no questions with
probabilities; the legal order and all decisions are code.

## Layout and ownership
| Path | Role |
|---|---|
| `classifier/types.py`, `ports.py`, `question_ids.py`, `settings.py`, `clock.py` | **Contracts. Do not edit** unless the lead asks; report needed changes instead. |
| `legal/ai_act.yaml`, `classifier/questions.py` | Legal corpus and Jev question wording |
| `classifier/jev.py` | Jev HTTP client, caches, fakes |
| `classifier/policy.py`, `policy.yaml`, `classifier/engine.py` | Decision logic (pure) and the engine that wires questions + Jev + policy |
| `classifier/db.py`, `audit.py`, `service.py`, `demo.py`, `auth.py` | Storage, audit chain, workflow, sandboxes, principals |
| `classifier/api.py`, `mcp_server.py`, `app.py` | Adapters (REST, MCP) and the ASGI app |
| `evals/` | Golden set, eval runner, threshold sweep |
| `deploy/` | Docker, nginx, deploy script |

Only edit files you own. Never edit another module to make your tests pass; write a fake instead.

## Standards
- Python ≥ 3.12, `from __future__ import annotations`, full type hints. `pyright --strict` must be clean on
  `classifier/`. No `Any` crossing a module boundary; no `# type: ignore` without a reason in the comment.
- `ruff check` and `ruff format` clean (config in `pyproject.toml`).
- Pydantic v2 models for data crossing boundaries; import shared models from `classifier/types.py`.
- No module-level mutable state. Inject dependencies (DB connection, `JevClient`, `Clock`, `Settings`).
- `policy.py` and `questions.py` are pure: no network, no DB, no clock, no env.
- Raise the typed errors from `classifier/types.py` (`NotFound`, `Forbidden`, `Conflict`, `BudgetExceeded`,
  `UpstreamError`, `Unauthorized`). No bare `except`; never swallow errors silently.
- Security: parameterised SQL only; cap input sizes; secrets are `SecretStr`, never logged or put in an
  exception message; use-case text is data and never treated as instructions.
- Docstrings say *why*, not what. Comments only where the code can't speak for itself.

## Tests
- `pytest`, one behaviour per test, names that state the rule, citing the article where there is one
  (e.g. `test_art6_3_profiling_blocks_exceptions`).
- No network in tests: use `httpx.MockTransport` or the fakes in `classifier/jev.py`.
- Cover failure paths (wrong role, wrong state, bad upstream answer), not only the happy path.
- Coverage target ≥ 90% on `classifier/`.

## Commands
`make lint`, `make typecheck`, `make test`, `make cov`, `make eval` (recorded answers, $0), `make eval-live`
(real Jev calls; needs `AI_GATEWAY_API_KEY`).

## Not legal advice
This is decision support. Every classification needs a human decision before it counts.
