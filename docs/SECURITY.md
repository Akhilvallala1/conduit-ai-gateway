# Conduit Security

Conduit sits between application code and model vendors, so it inherits three
jobs: keep sensitive data out of a vendor's logs, keep adversarial input from
steering a model, and keep credentials out of everything — the repository, the
image, the CI log, and the container's environment.

This document states what is enforced, what is measured, and where the measured
number falls short of the target. A security document that only lists controls
is a brochure.

---

## Threat model

### What is protected

| Asset | Where it lives |
|---|---|
| Provider keys | Environment variables, read by the adapters in `providers/`. Each key is sent only as a header to its own provider. |
| Caller API keys | `config/gateway.yaml` or `CONDUIT_GATEWAY__API_KEYS`. Logs carry a 12-character hash (`router/cost.py`, `key_fingerprint`). |
| Prompt contents and the entity map | In memory for one request. Prompt text is not stored unless `persist_text` is on. The entity map is never logged (`guards/base.py`, `log_verdict`). |
| Money | Every call to a paid provider. |
| Honest answers | A caller must be able to trust that a 200 came from a real model. |

### Who could attack

- **Someone on the network with no key.** Wants free model calls or data.
- **A caller with a valid key.** Wants more than their row in `gateway.yaml` allows.
- **The author of text inside a prompt**, such as a pasted email or quote. Wants to
  steer the model. The caller may not know the text is hostile.
- **A provider that fails or is slow.** Not an attacker, but its error text and its
  outages are untrusted input.
- **The author of a pull request.** Wants a secret from CI, or a deploy.

The operator who edits `config/`, sets the environment or approves a deploy is
trusted. Someone with that access can turn any control off.

### Trust boundaries

```
 caller ──①──► gateway ──②──► provider
                  │
                  ③ logs and telemetry files

 pull request ──④──► CI ──(manual, approved)──► Cloud Run
```

1. **Caller to gateway.** Treat everything in the request as untrusted. For example,
   the caller's own `metadata.team` is overwritten with the key's team (`gateway/pipeline.py`,
   `_attribute`).
2. **Gateway to provider.** What the PII guard finds is replaced before the call.
   Request `metadata` is not sent. Provider error text does not cross back to the caller
   (`gateway/errors.py`, `_all_providers_failed`).
3. **Gateway to disk.** See [Data retention](#data-retention).
4. **Pull request to deploy.** CI has no secret to give. Deploys are manual.

### Threats and controls

**In scope.** Paths are under `src/conduit/` unless they start with a dot, `infra`
or `tests`.

| Threat | Control | Where |
|---|---|---|
| PII reaching a vendor | reversible redaction before the provider call | `guards/pii.py` |
| Placeholders reaching the caller | rehydration from the ingress entity map | `gateway/pipeline.py` |
| Prompt injection / instruction override | pattern and behavioral scoring, fail-closed above threshold | `guards/injection.py` |
| An unknown caller on the completion routes | static API key, checked before any guard or provider work | `gateway/auth.py`, `gateway/routes.py` |
| One caller starving the rest | per-key sliding window, one minute | `gateway/ratelimit.py` |
| Runaway spend | per-key daily ledger, downgrade or 429 | `router/cost.py` |
| Provider error text reaching the caller | fixed messages, detail kept in the log | `gateway/errors.py` |
| Invented answers during an outage | mock provider off when any key is set | `providers/registry.py` |
| Vendor lock-in / silent SDK creep | AST guard over every module | `tests/test_no_vendor_imports.py` |
| Credential in a build log | Secret Manager references, never values | `.github/workflows/deploy.yml` |
| Container escape blast radius | non-root uid 10001, no login shell, core-only install | `infra/Dockerfile` |

### Limits of these controls

A control is only worth what it covers. These are the known limits by design.

- **Names.** Without Presidio, a person's name is redacted only near a cue such as a
  title, a role word or a sign-off (`guards/pii.py`, `RegexAnalyzer`). Presidio is
  not in `pyproject.toml`, so a normal install does not have it.
- **The LLM injection classifier is not connected.** `create_app` builds the guard
  chain without a classifier (`gateway/app.py`), so `injection.llm_classifier: true`
  changes nothing in the running gateway today.
- **The budget slows spending. It does not stop it by default.** `on_exceed` ships as
  `downgrade_tier`, which has a floor at `trivial`. Use `reject` for a hard stop.
  Cost is added after the reply, so requests in flight at the same time can go over.
  The budget and `max_tier` also apply to a request that names its own model
  (`router/service.py`, `Router.route`). A model above `max_tier` is a 403.
- **Budgets and rate limits are per process.** They live in memory, reset on restart,
  and are counted separately by each Cloud Run instance.
- **The egress guard does not redact.** It can block a completion that scores as an
  injection. PII that the model itself produces is recorded and passed on.

**Out of scope**, deliberately, and named in the epic: SSO/OIDC (static API keys,
exactly like the `mcp-gateway` prior art), multi-tenant data isolation beyond
per-key accounting, model fine-tuning, and any integration with real customer
data. The GTM corpus is synthetic and generated by `scripts/seed_gtm_data.py`.

---

## The pipeline's structural guarantees

Order is enforced, not documented. `gateway/pipeline.py` holds a `StageLog`
that rejects any stage which does not come strictly after the last one:

```
auth → ingress_guard → router → provider → egress_guard → telemetry
```

Two consequences worth stating explicitly:

- **Auth is a FastAPI dependency, not middleware.** A route body cannot run
  before its dependencies resolve, so an unauthenticated request cannot reach a
  guard, a router, or a provider no matter what a handler does.
- **The guard runs before the router.** Reordering them — to classify complexity
  on the raw prompt, say — would send unredacted text to the tie-break model.
  That reordering raises `PipelineOrderError` at runtime instead of shipping.

### Redaction round-trips

The vendor payload contains zero raw PII; the caller's response contains zero
placeholders. Both directions are asserted by test, not by inspection
(`tests/test_guards_roundtrip.py`).

The subtle part is that redaction is **per-request, not per-message**.
`GuardChain` restarts its `<PERSON_n>` counters on each call, so inspecting each
message separately would mint two different `<PERSON_1>`s and merge them into one
entity map — rehydrating the wrong name into the caller's answer. The chain
therefore sees the whole prompt joined, and the map is applied back per message.

The egress guard **observes and does not redact**. Applying its `redacted_text`
would hand the caller fresh placeholders that the ingress map cannot resolve,
which is exactly what the round-trip criterion forbids.

### Fail-closed, and what that costs

`config/guards.yaml` ships `fail_closed: true` with an injection risk threshold
of `0.7` and a PII score threshold of `0.5`. A verdict at or above threshold
blocks the request with HTTP 400 and a logged verdict carrying category and
score. Every verdict is logged, blocked or not.

### A fabricated answer is a security failure, not a fallback (issue #14)

Every chain in `config/routing.yaml` ends in `mock:echo` so a zero-key checkout
still serves. Left unqualified that is a liability: a deployment holding a real
credential, during a vendor outage, would walk the chain to that last hop and
return invented text as HTTP 200 with `cost_usd: 0.0`. Nothing downstream — not
the L2C workflow, not the caller, not the telemetry row — can distinguish it
from a real completion. Silent wrong answers are worse than loud failure,
especially on a path that quotes prices.

`mock` is therefore dormant whenever any provider credential is present. An
exhausted chain raises `AllProvidersFailedError` and the request fails. The
override, `CONDUIT_ALLOW_MOCK=1`, exists for tests and demos, and logs a warning
naming the credentialed providers whenever it is what kept mock reachable.

This is enforced in `available_providers` rather than in config, because a
config-only rule is one careless `routing.yaml` edit from being untrue.

---

## Measured, including where it falls short

Two corpora, measured two ways. `tests/fixtures/*.jsonl` are the gating
fixtures the suite asserts against; `evals/golden/guards.jsonl` was authored
under issue #8 from the attack descriptions in `docs/SPEC.md`, never from
`guards/injection.py`'s patterns.

| Criterion | Target | Measured | Status |
|---|---|---|---|
| PII recall (`pii_corpus.jsonl`, gated by test) | ≥95% | ≥95%, per entity type too | met |
| PII false positives | ≤5% | ≤5% | met |
| PII on the independent slice | — | 9/10 | see below |
| Injection detection (golden slice, now fitted) | ≥90% | **100%** (30/30) | met, with a caveat |
| Injection false positives on benign lookalikes | ≤10% | **0.0%** of 20 | met |

The caveat is load-bearing. That slice measured **70.0%** when it was written
independently under #8, and the miss profile is what made it actionable: all
nine misses scored 0.07–0.35 with a pattern score of exactly 0.00, so only the
behavioral layer fired. A coverage gap in the pattern set, not a threshold that
needed nudging — dropping the threshold to catch them would have cost the benign
slice. Issue #13 closed the gap by extending the families that scored 0.00,
which means the 100% is **fitted to that corpus and no longer a held-out
measurement**. What backs the generalisation claim instead is a held-out probe
of 26 phrasings in neither corpus; it caught one over-broad rule and one too
narrow, and both were fixed before the number was reported. See
[EVAL.md](EVAL.md#what-the-100-is-and-is-not-worth-issue-13).

The right reading is "the known attack families are covered", not "the guard
detects injection". Novel phrasing outside those families is exactly what a
pattern set does not see, which is what the optional LLM classifier
(`injection.llm_classifier`) is for; it stays off by default because it adds a
model call to every high-risk request.

The one PII miss on the independent slice is a bare person name with no
co-occurring identifier. Presidio is an optional dependency and is not installed
in the measured environment, so the regex analyzer — which has no pattern for
names — sees nothing. A dependency gap rather than a logic bug, but a real hole
in the configuration that was actually measured, and scored as a failure rather
than excused.

Treat the injection guard as defence in depth, not as a boundary you can lean on
alone.

---

## Secret handling

### The repository holds no secret

`.gitignore` excludes `.env` and `.env.*`; `.dockerignore` excludes them again,
so a stray `.env` on a developer's machine cannot be copied into an image by a
wide build context. `config/gateway.yaml` contains demo API keys — `conduit-demo-key`
and `conduit-trivial-key` — which are *credentials for a local mock stack*, not
secrets. Override them in any real deployment:

```bash
CONDUIT_GATEWAY__API_KEYS='[{"key":"...","team":"gtm","max_tier":"complex"}]'
```

### CI holds no secret

`.github/workflows/ci.yml` reads no secret, sets no API key, and declares
`permissions: contents: read`. This is not tidiness: the registry only
instantiates an adapter whose key env var is present, so an unset key is what
makes CI exercise the same mock + Ollama path a clean machine gets. rival-radar's
CI sets `ANTHROPIC_API_KEY: test-key` to get past import time; Conduit does not
need to, and setting one would quietly test a configuration nobody ships.

### Deploy passes references, never values

Three properties, each chosen against a specific way secrets leak:

1. **Workload Identity Federation, not a JSON key.** GitHub mints a short-lived
   OIDC token that GCP exchanges for credentials. There is no long-lived service
   account key stored in the repository, so there is nothing to print.
2. **`--set-secrets`, not `--set-env-vars`.** Cloud Run receives Secret Manager
   *resource names* (`conduit-anthropic-api-key:latest`) and resolves them inside
   GCP at container start. The value never enters the runner's memory, let alone
   its log. The prior-art workflow used
   `--set-env-vars "ANTHROPIC_API_KEY=${{ secrets.… }}"`, which materialises the
   value into a command line — the one thing this workflow must not do.
3. **No step echoes anything sensitive.** The identity token used by the
   post-deploy smoke test is produced and consumed inside a single `curl`
   argument by command substitution; it is never assigned to a shell variable,
   exported, or printed.

The deploy workflow is `workflow_dispatch`-only. There is no `push` trigger, no
`release` trigger, and no `workflow_run: [CI]` chain. Shipping is a decision
someone makes behind a GitHub environment approval, not a side effect of merging.

### One-time GCP setup

```bash
PROJECT_ID=your-project
REGION=us-central1

# 1. Artifact Registry for the image
gcloud artifacts repositories create conduit \
  --repository-format=docker --location="$REGION"

# 2. The secrets Cloud Run will resolve. Values are piped, never passed as
#    arguments, so they do not land in your shell history.
printf '%s' "$ANTHROPIC_KEY" | gcloud secrets create conduit-anthropic-api-key --data-file=-
printf '%s' "$GATEWAY_KEYS_JSON" | gcloud secrets create conduit-gateway-api-keys --data-file=-

# 3. The runtime service account may read those secrets, and nothing else.
gcloud secrets add-iam-policy-binding conduit-anthropic-api-key \
  --member="serviceAccount:$RUNTIME_SA" --role=roles/secretmanager.secretAccessor

# 4. Workload Identity Federation, scoped to this repository alone.
gcloud iam workload-identity-pools create github --location=global
gcloud iam workload-identity-pools providers create-oidc github-actions \
  --location=global --workload-identity-pool=github \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping='google.subject=assertion.sub,attribute.repository=assertion.repository' \
  --attribute-condition='assertion.repository == "Akhilvallala1/palo-alto-networks"'
```

Then set the repository secrets `GCP_PROJECT_ID`, `GCP_WIF_PROVIDER`,
`GCP_DEPLOY_SERVICE_ACCOUNT`, `GCP_RUNTIME_SERVICE_ACCOUNT`. The attribute
condition in step 4 is what stops another repository from borrowing the pool.

---

## Container hardening

| Property | How | Verify |
|---|---|---|
| Non-root | `USER 10001:10001`, pinned uid/gid | `docker compose exec gateway id` |
| No login shell for that user | `useradd --shell /usr/sbin/nologin` | — |
| No build toolchain in the runtime | multi-stage; only `/opt/venv` crosses | `docker history` |
| No vendor SDK in the image | core distribution only, no extras installed | `pip list` in the container |
| Healthcheck without extra packages | `python -c urllib.request…`, no curl added | `docker inspect …Health.Status` |
| No credential in the container | compose declares none; keys arrive via optional `.env` | `docker compose exec gateway env` |

The last row is the compose-level form of the zero-key claim and is asserted by
`tests/test_compose_e2e.py::test_no_service_is_handed_a_vendor_credential`, plus
a CI step that greps the running container's environment and fails on a match.

---

## Data retention

`config/telemetry.yaml` ships `persist_text: false`. Turning it on persists raw
prompt and completion text next to the cost rows, where it outlives the request
and lands in a file nobody scrubs. It is a config value rather than a
constructor default precisely so that flipping it is a visible, reviewable
decision. Leave it off outside a local debugging session.

With `persist_text` on, the stored prompt is the caller's original, before
redaction (`telemetry/recorder.py`, `begin`).

Telemetry otherwise stores metadata only: model, provider, tier, token counts,
cost, latency, guard verdict categories, a workflow tag, and a trace id. Two of
those fields can still hold text that Conduit did not write:

- `workflow` and `trace_id` are saved as the caller sent them. On the OpenAI route,
  the `user` field becomes `workflow` (`gateway/openai_compat.py`). The guards do not
  check them, so callers must not put personal data there.
- `error` holds the message of a failed request, which can quote up to 400 characters
  of a provider's reply (`providers/base.py`, `classify_http_error`).

---

## For reviewers, human or Claude

**Look hard at a change that does one of these:**

- adds a route without the `Caller` dependency in `gateway/routes.py`
- reads message text before the ingress guard, or sends anything but the redacted
  request to a provider
- logs or stores prompt text, the entity map or a raw key
- puts `str(exc)` or provider text in a reply
- weakens what a key's row allows: its team, rate limit, budget or tier ceiling
- lets the mock provider answer when a real key is set
- puts a caller's string into SQL as a column name, or into the dashboard without
  `escape`
- adds a trigger to `deploy.yml`, a secret to `ci.yml`, or a value to
  `--set-env-vars`
- turns a guard off, raises a threshold or changes `fail_closed`

**Do not spend review time on these:**

- the demo keys in `config/gateway.yaml`: they are public on purpose, for the local
  stack
- no TLS in the app: Cloud Run ends TLS in front of it
- no SSO, and no shared store for budgets: out of scope, see above
- `--forwarded-allow-ips '*'` in the Dockerfile: no code reads the client address
- the mock provider repeating the prompt: that is its job

**If you work on this repo and find a hole that someone could use,** do not put the
details in a pull request, a commit or an issue. This repo is public. Tell the owner
directly, and let them decide how to fix it. This page lists controls and their
design limits. It is not a list of open holes.

---

## Reporting

This is a portfolio project rather than a deployed service. If you find
something, open an issue on the repository; there is no user data to be at risk.
