# Review log: what the coding agents wrote and what I changed

Each module after the contracts was written by a coding subagent against fixed contracts
(`classifier/types.py`, `ports.py`, `question_ids.py`) and reviewed by me before merging.
How it was checked each time: ruff, strict pyright, the module's tests, coverage, and a read of the
security-relevant paths.

## Legal corpus and questions (`legal/ai_act.yaml`, `classifier/questions.py`)
- **Wrote:** 55 corpus entries (paraphrases, not quotes), 48 Jev instructions that each end with the same
  injection guard, versions as content hashes. 165 tests.
- **Checked:** it fetched Art. 2, 5, 6, 49, 50 and Annex III and found no paragraph mismatches. I read the
  instructions for 5(b), 6(3)(a) and 2(10): carve-outs are encoded (fraud detection, legal persons, "answer no
  if it ranks people").
- **Flagged for a lawyer, kept as is:**
  - Pending amendments: the site shows new Art. 6(1a)-(1c), likely from the Digital Omnibus. The corpus follows
    the 2024/1689 text, and its version string says so.
  - Deliberate broadenings: 6(d) is answered yes even when the assessment is based solely on profiling, which
    Art. 5(1)(d) covers. 4(b) also covers scores that inform decisions. Both lean towards high-risk on purpose.
  - Some wording draws on recitals (24, 53, 55, 61) and the definitions in Art. 3. That is interpretation and
    needs a legal read.
  - Art. 2(10) lifts only the duties of personal-use deployers. The question asks for "yes" only when the
    assessment concerns that personal use.
- **Changed:** nothing.

## Jev client (`classifier/jev.py`)
- **Wrote:** HTTP client in Cherry's wire format, answer validation, 503 retries, 429 → budget error,
  memory/file caches, fixture and static fakes. 72 tests, 100% coverage, strict pyright clean.
- **Checked:** transport errors are raised `from None` with only the exception type, because httpx
  exceptions carry the request and the request carries the bearer key. The repr shows no key. The cache is
  checked before the key, so replays work offline.
- **Changed:** the 0.042 $/M price was duplicated in `jev.py` and `settings.py`. Moved it to one constant in
  `settings.py`, which both use.
- **Known gap, kept:** if Jev returns a malformed answer after a paid call, that call's cost is not recorded
  against the daily cap. The cost is about $0.0002 per call, so I left it as a follow-up.

## Storage, workflow, audit, demo, auth (`db.py`, `audit.py`, `service.py`, `demo.py`, `auth.py`)
- **Wrote:** use cases with versions, classifications, review and four-eyes approval, budget caps, stats,
  hash-chained audit with SQLite triggers, sandboxes, token auth. 73 tests, 100% coverage.
- **Departures it made, all accepted:**
  - The lock is an RLock on the shared connection. A lock held only by the service would let sandbox creation
    and a classification collide in one SQLite transaction.
  - Engine runs still in flight count against the budget, so parallel requests can't each squeeze under the cap.
  - The audit-delete escape hatch only opens for tenants that are still demo sandboxes.
  - Sandbox ids are stored hashed, because they are bearer capabilities.
  - Audit payloads hold an input hash, not the use-case text.
- **Checked:** read `review()` line by line. Four-eyes triggers on any downgrade outcome and on any override to
  a lighter outcome than the agent's.
- **Changed:** an override to the agent's own outcome was accepted and counted as disagreement, which would
  inflate the override rate the monitoring relies on. Now refused with "use confirm", with a test. I also fixed
  the `Stats` docstrings to say the rates are per review decision.
- **Kept as follow-up:** the budget check uses the full estimate even for runs that will hit the cache, so near
  the cap a free cached run can be refused. That fails safe.

## Evals (`evals/`)
- **Wrote:** 20-case golden set, metrics (lenient and strict recall, precision, abstention, citation hit rate,
  false negatives), eval runner with a CI gate, threshold sweep. 25 tests. It smoke-tested end to end against
  the real engine with synthetic answers.
- **Checked:** the gate counts `needs_legal_review` as caught, because a person decides, but fails when a
  prohibited case is predicted as merely high-risk.
- **Changed:** ignored `evals/results/` in git.
- **Labels:** the 20 expected outcomes are v0 labels by the engineer. The user reviews them before the live run.

## REST adapter (`classifier/api.py`)
- **Wrote:** 13 routes, one principal dependency (demo headers or bearer), one DomainError → status handler,
  OpenAPI texts that state the human-decision rules. 33 tests, 100% coverage.
- **Checked:** the factory refuses to start if demo mode and sandboxes disagree, so a production config can't
  expose the header-based demo identity. Only method, path, status and code are logged, never bodies or sandbox
  ids.
- **Found by the agent, kept:** with `from __future__ import annotations`, FastAPI can't resolve a dependency
  defined inside the factory and silently turns it into a query parameter. It used the default-value form and
  added a test that would catch the regression. 422 bodies echo the input back to the caller only, which is
  the FastAPI default.
- **Changed:** nothing.

## MCP adapter (`classifier/mcp_server.py`)
- **Wrote:** 15 tools with typed params and output schemas, read-only hints, a demo walkthrough prompt, a
  principal resolver, and transport security (Host and Origin checks). 23 tests, 100% coverage, including
  production auth over real streamable HTTP.
- **Checked:** validation errors name the field and the rule but never echo the rejected value. Demo tools
  refuse outside demo mode. The prompt only exists in demo mode.
- **SDK quirks it found (mcp 2.3):** FastMCP was renamed MCPServer; the protocol is sessionless; a mounted app's
  lifespan must be entered by the parent; the SDK's client uses `httpx2`.
- **Changed:** nothing.

## App wiring and deploy (`classifier/app.py`, `deploy/`)
- **Wrote:** app factory (no module-level app), the MCP lifespan entered from the parent, exact-path rewrite so
  POST /modulos/mcp isn't redirected, JSON logs without bodies or query strings, Dockerfile (non-root, deps
  only, runs from source), compose (read-only FS, cap_drop ALL, no-new-privileges, 256 MB), nginx with a rate
  limit, deploy and env-init scripts. 16 tests.
- **Checked:** `init_env.sh` greps the key line straight into a mode-600 temp file on the host and only reports
  "copied" or "not found". The key never crosses the wire or reaches a terminal.
- **Changed:** `make run` still pointed at the removed module-level app; switched it to the factory.
- **Kept as follow-up:** no lockfile yet (image builds take the newest allowed versions); single worker by
  design (SQLite + in-process budget reservations).
