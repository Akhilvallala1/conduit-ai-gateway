# Changelog

## 0.3.0 (2026-12-25)

### Behavior change: a key's limits apply to a request that names its model

`max_tier` and the daily budget now apply in the same way to every request. When
a request names a model:

| The model is | You get |
|---|---|
| Within the key's limits | The model you named, as before |
| Above the key's `max_tier` | The model the router picks for that key |
| Above the downgraded tier, when the key is over budget and `on_exceed` is `downgrade_tier` | The model the router picks at the downgraded tier |

A model counts as the lowest tier in its `tiers` list in `config/models.yaml`. A
model that is not in that file counts as `complex`.

These replies are still HTTP 200. The `model` field names the model that
answered, so read it there if your code depends on one model. Over budget, the
`X-Conduit-Budget-Exceeded` header says `action=downgrade_tier`. To let a key use
a larger model, raise its `max_tier` or `daily_budget_usd` in
`config/gateway.yaml`.

`on_exceed: reject` is the same as before: a key over its budget gets a 429.

### Fixed

- A named model that is within the key's `max_tier` is kept when the prompt itself
  is above that tier. Before, the router's own pick replaced it.

## 0.2.0 (2026-12-25)

### Behavior change: `finish_reason` is now the provider's real reason

Code that calls Conduit and checks for `"stop"` may need a change. Before,
`POST /v1/chat/completions` worked out `finish_reason` from the token count, so
a refused reply, or one cut off by the context window, was reported as `"stop"`.
Now `"stop"` means that the model finished its reply.

| `finish_reason` | When you get it | Before 0.2.0 |
|---|---|---|
| `stop` | The model finished, including exactly on the token limit | `stop`, or `length` when it finished exactly on the limit |
| `length` | The reply hit the token limit | `length` |
| `length` | The context window is full, or the provider gave a reason that Conduit doesn't know | `stop` |
| `content_filter` | The provider refused or filtered the reply | `stop` |

These replies are still HTTP 200, and `content` can be empty or incomplete. When
a provider gives no reason, as `mock:echo` does, `finish_reason` still comes from
the token count.

If your code handles anything other than `"stop"` as an error or a retry, decide
what it does with `content_filter`. The same request can be refused again.

### Added

- `POST /v1/complete` returns two more fields. Both are `null` when the provider
  gives no reason:
  - `finish_reason`: `stop`, `length` or `content_filter`, as in the table.
  - `stop_reason`: the provider's own word, for example `refusal`.
- `POST /v1/chat/completions` returns the provider's own word in
  `x_conduit.stop_reason`, when there is one.

Nothing was removed or renamed. Streaming is not affected: `stream: true` is
still rejected with a 400.
