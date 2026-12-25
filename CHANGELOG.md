# Changelog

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
