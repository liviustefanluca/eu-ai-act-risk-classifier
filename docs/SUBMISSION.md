Option B, deep: a high-risk classification agent for the EU AI Act. I built it and it runs live:

- Swagger (demo, no sign-in): https://liviustefanluca.cloud/modulos/api/docs — POST /v1/demo/sandboxes, then send X-Sandbox-Id
- MCP for Claude: claude mcp add --transport http ai-act https://liviustefanluca.cloud/modulos/mcp — then "run the classify_walkthrough prompt"
- Code: https://github.com/liviustefanluca/eu-ai-act-risk-classifier

Python, FastAPI + MCP over one service layer, SQLite. 442 tests, 99% coverage, strict pyright. Decision support, not legal advice.

## 1. Agent design and implementation

What it does. Someone describes an AI use case. The agent returns one of six outcomes: prohibited, high_risk, needs_legal_review, not_high_risk_art6_3, not_high_risk, out_of_scope. It shows the legal path with a probability and a citation at each step, lists Art. 50 transparency duties, and says what a human must decide.

Inputs. A short form: description, intended purpose, sector, who is affected, whether the output decides or informs decisions about people, profiling (yes/no/unknown), Annex I product law, third-party conformity, EU market. "Unknown" is allowed and raises uncertainty instead of being guessed.

The key design choice: the legal order is code, the model only answers questions. The order is fixed: Art. 2 scope, then Art. 5, Art. 6(1) with Annex I, Art. 6(2) with Annex III, the Art. 6(3) exceptions (blocked by profiling), then Art. 50. The judgment model is Jev (typesafe-ai/jev via the Vercel AI Gateway), which answers typed yes/no questions with probabilities. All 48 questions go in one call per classification. Jev never writes prose, so it cannot invent a legal conclusion or a citation.

Uncertainty policy (versioned, policy.yaml):
- Triggers (Art. 5, Annex I/III, profiling, Art. 50): yes at p ≥ 0.6, no at p ≤ 0.15.
- Exceptions (Art. 2 exclusions, Art. 6(3)): claimed only at p ≥ 0.85. They lift obligations, so they must be clear.
- Anything between the two thresholds is uncertain. If the uncertainty could make the outcome stricter, the case goes to needs_legal_review. Uncertainty never resolves to a lighter outcome.
- Facts the user states can only make it stricter: "profiles people = yes" overrides the model, while a stated "no" is still checked against the description.

Tools. Jev evaluation (cached by a hash of input, wording and model), legal lookup, audit trail, stats. Claude is the conversational front end over MCP: it asks for missing details, calls classify_use_case and explains the result. It can propose but never decide.

## 2. Legal citations

Each question maps to one fixed entry in a versioned corpus (legal/ai_act.yaml, 55 entries: Art. 2(3)/(6)/(8)/(10), 5(1)(a)–(h), 6(1)(a)/(b), Annex III points 1(a) to 8(b), 6(3)(a)–(d) and the profiling rule, 6(4), 49(2), 50(1)–(4)). Each entry holds a paraphrase, the reference and the official URL. Question wording encodes the carve-outs: biometric verification under 1(a), fraud detection under 5(b), travel documents under 7(d), campaign tools under 8(b). Every classification stores the corpus, question and policy versions, so any old decision can be explained exactly as it was made.

Example from the live service: a CV screener that auto-rejects applicants came out high_risk, citing Art. 6(2) and Annex III 4(a) at p = 0.99, and the Art. 6(3) third subparagraph because profiling at p = 0.78 blocks every exception. A 6(3) outcome also lists the Art. 6(4) documentation and Art. 49(2) registration duties.

Limits I flagged for a lawyer. The corpus follows the 2024/1689 text; amendments shown online, such as Art. 6(1a)–(1c), are not reflected. Two questions lean strict on purpose: 6(d) is asked even when the assessment is based solely on profiling, and 4(b) also covers scores that inform decisions.

## 3. Human-decision points

- Every classification starts as proposed. Nothing counts until a person confirms it or overrides it with a reason.
- needs_legal_review cannot be confirmed. A person must choose the outcome.
- Four-eyes on downgrades. not_high_risk, not_high_risk_art6_3, out_of_scope, and any override to a lighter outcome than the agent's need approval by a second, different person. These are the decisions that remove obligations.
- Agent identities (e.g. Claude acting on its own) can classify but get 403 on review and approval.
- Changing the use case creates a new version and a new classification. Final decisions stay attached to the version they judged.
- Every write appends to a hash-chained audit trail, one chain per tenant. SQLite triggers block edits and deletes. /audit/verify names the first broken link if anything is tampered with. Payloads hold an input hash, not the use-case text.

## 4. Evaluation before and after release

Before release:
- Golden set v0: 20 labelled cases covering every path. Labels are mine, reviewed but not yet by counsel. Three are marked borderline: a CV formatter (6(3)(a)), a judges' research assistant and recidivism scoring.
- Primary metric: recall on prohibited plus high-risk. A false negative is the costly error. Abstaining counts as caught, because a person then decides; I also report strict recall.
- Live run on Jev:

| metric | result |
|---|---|
| high-risk/prohibited recall | 1.00 (no misses) |
| prohibited recall | 1.00 |
| precision | 1.00 |
| exact accuracy | 0.85 |
| abstention | 0.15 (3/20) |
| citation hit rate | 0.94 |
| cost | $0.0003 per case |
| latency | p50 401 ms, p95 545 ms |

- The three abstentions were voter micro-targeting (manipulation under Art. 5(1)(a)?), recidivism (Art. 5(1)(d)?) and the CV formatter (is it Annex III at all?). These are the questions a lawyer would also ask.
- Threshold sweep over the recorded answers ($0): the "no" threshold drives abstention (0.05 → 65–70%, 0.10 → 30–35%, 0.15 → 10–15%), with zero misses everywhere. I kept 0.6/0.15/0.85. A trigger threshold of 0.5 saves one abstention out of 20, which is too few to tune on.
- CI gate: the recorded answers replay for free on every commit. The build fails if recall drops below 0.95 or any prohibited case is missed.
- Next: counsel labels 50–100 cases. Then a shadow period where the agent runs beside the current manual process and nobody relies on it until agreement is measured.

After release:
- Agreement with reviewers: override rate per outcome. Overrides to the agent's own outcome are refused, so the rate measures real disagreement.
- Sampled second-opinion audits of final decisions.
- Every override and abstention becomes a new eval case.
- Any change to corpus, wording, policy or model re-runs the stored cases and flags changed outcomes before release.

## 5. Production monitoring

/v1/stats per tenant: outcomes, abstention rate, override rate by agent outcome, pending downgrades, cost today vs cap, cache hit rate, latency p50/p95. I'd alert on:
- a spike in overrides or abstentions (drift or a wording problem)
- cost above 80% of the cap
- Jev errors or 429s
- a broken audit chain

Logs are one-line JSON without request bodies or query strings. I'd also watch the input mix, e.g. a new sector appearing, and amendments to the Act, which trigger a corpus version and a re-run.

## 6. Cost control

- One Jev call per classification, about 7k input tokens at $0.042/M: $0.0003 measured. Only input tokens are billed.
- Results are cached by a hash of input, wording and model, so a re-run is free.
- Budget is checked before the call: a global daily cap ($1 on the demo) and a per-sandbox cap (30/day). Runs in flight are reserved, so parallel requests can't overshoot. Over the cap the API returns 429 and nothing degrades silently.
- Input length is capped, the body limit is 64 KB, and nginx rate-limits per IP.
- Security around cost: the key lives only in a mode-600 env file on the server. Prompt training is disallowed and the provider is pinned. The use-case text is data; Jev returns only probabilities, so an injection can at most skew a number, which the conservative policy and human review absorb.

## 7. What I'd do first

Before touching prompts: sit with counsel and label 50–100 real use cases, borderline ones first (6(3) exceptions, fraud vs credit scoring, profiling, Art. 5(1)(d)). That set defines "works", tunes the thresholds and becomes the regression suite. Then a shadow run with one risk team.

## How I owned the agents' code

I wrote the contracts (types, ports, question IDs) and the policy myself. Seven coding subagents built the other modules in parallel, each owning its own files, against those contracts. I reviewed every module (ruff, strict pyright, tests, coverage, a read of the security paths) and logged it in docs/REVIEW_LOG.md. Examples of what I changed:
- an "override" to the agent's own outcome was accepted, which would have inflated the override metric; now it's refused with a test
- a duplicated price constant
- a broken make target

Examples of what I accepted:
- a connection-level lock, because a service-level lock would let two SQLite transactions collide
- error messages from the Jev client carry only the exception type, because httpx errors carry the request and therefore the bearer key
- hashed sandbox ids, because they are bearer capabilities
