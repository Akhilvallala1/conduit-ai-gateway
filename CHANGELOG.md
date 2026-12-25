# Changelog

## 0.3.0 (2026-12-25)

### Behavior change: a key's limits apply to a request that names its model

`max_tier` and the daily budget apply in the same way to every request. When a
request names a model in `config/models.yaml`:

| The model is | You get |
|---|---|
| Within the key's limits | The model you named |
| Above the key's `max_tier` | HTTP 403, code `model_not_allowed` |
| Any model, when the key is over budget and `on_exceed` is `reject` | HTTP 429, code `budget_exceeded` |
| Above the downgraded tier, when the key is over budget and `on_exceed` is `downgrade_tier` | HTTP 200 from the model the router picks at the downgraded tier |

A model counts as the lowest tier in its `tiers` list. So a model with
`tiers: [standard, complex]` is open to a key with `max_tier: standard`. The 403
comes first when a request is over both limits.

If your code names a model, handle the 403: name a model within the limit, or
leave `model` out and the router picks one. The error names the limit, the model
and the tier it needs. To let a key use a larger model, raise its `max_tier` in
`config/gateway.yaml`.

`config/routing.yaml` ships with `on_exceed: downgrade_tier`. On those replies the
`X-Conduit-Budget-Exceeded` header says `action=downgrade_tier`, and `model` names
the model that answered. Set `on_exceed: reject` if you want an error instead.

A named model within `max_tier` is kept when the prompt itself is above that tier.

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
