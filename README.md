# Chat Completions Examples

This repository is a staged walkthrough of OpenAI Chat Completions in Python.
It is organized around two concrete workflows:

- `standard`: request/response Chat Completions where the API returns one final response.
- `streams`: streaming Chat Completions where content arrives incrementally as chunks.

Each folder is intentionally numbered. Start at `01-simple.py` and move upward.
Each example adds one production concern at a time so the tradeoffs stay visible.

## Setup

Install the package in editable mode:

```bash
pip install -e .
```

Install development tools:

```bash
pip install -e ".[dev]"
```

Set your OpenAI API key in the environment before running examples:

```bash
export OPENAI_API_KEY="..."
```

Run checks:

```bash
pytest
ruff check .
```

## How To Use This Repo

Read each track in order. Do not start with the most complete file unless you
already understand the earlier steps. The later examples are easier to trust
when you can see exactly why each layer was added.

Use the `standard` track when you want the simplest request lifecycle: send a
prompt, wait for the whole answer, then process the result.

Use the `streams` track when user experience matters during generation: showing
tokens as they arrive, measuring time to first token, or reacting to partial
output.

## Standard Workflow

Standard Chat Completions are the right default for small scripts, background
jobs, tests, and workflows where the caller only needs the final answer.

The core workflow is:

1. Create an OpenAI client from environment configuration.
2. Send developer and user messages.
3. Read the assistant message from the response.
4. Capture metadata such as model, request ID, finish reason, and usage.
5. Add safeguards: errors, logging, retries, configuration, and refactoring.

### `standard/01-simple.py`

Represents the smallest useful non-streaming request.

Why it matters:

- Establishes the baseline request/response shape.
- Shows where assistant content, finish reason, model, request ID, and usage live.
- Keeps the example free of operational concerns so the API call is easy to see.

What to look out for:

- It relies on default environment configuration.
- It has no error handling.
- It is not meant to be the final shape of application code.

### `standard/02-enhanced.py`

Adds the first practical safeguards around the simple request.

Why it matters:

- Accepts a prompt instead of hard-coding the full request path.
- Measures latency and content length.
- Groups common OpenAI SDK failures into categories that are easier to act on.

What to look out for:

- Errors are converted into `RuntimeError` for a simple script interface.
- There is still no logging.
- There is still no retry policy.

### `standard/03-observability.py`

Adds console logging to the non-streaming flow.

Why it matters:

- Makes each request traceable through request ID, model, latency, finish reason,
  content length, and usage.
- Logs categorized errors with status and request ID.
- Separates returned data from operational diagnostics.

What to look out for:

- Logs should avoid sensitive prompt or response content in real applications.
- Usage logging is useful for cost and token behavior, but it should be shaped
  for your actual monitoring system.

### `standard/04-resilience.py`

Adds explicit retry behavior for transient failures.

Why it matters:

- Disables SDK retries so the example retry policy is visible.
- Uses bounded randomized exponential backoff.
- Retries only connection failures, selected transient status codes, and server
  errors.
- Fails fast for authentication, permission, malformed request, and not-found
  errors.

What to look out for:

- Retrying every error makes failures slower and can worsen rate limits.
- Backoff should be bounded so retries do not hang forever.
- Only retry operations that are safe to repeat.

### `standard/05-configuration.py`

Moves operational defaults into a validated configuration object.

Why it matters:

- Keeps model, prompt, timeout, retry, and logging settings in one place.
- Makes defaults explicit and easier to change.
- Validates configuration before the request path runs.

What to look out for:

- Configuration should become environment-driven in a real service.
- Validation should fail early at startup, not in the middle of a user request.

### `standard/06-refactor.py`

Extracts helper functions from the configured standard flow.

Why it matters:

- Separates message construction, response summarization, error raising, and
  retry handling.
- Makes the client method easier to scan.
- Preserves behavior while improving maintainability.

What to look out for:

- Refactoring should not change the observable request behavior.
- Helper functions should have clear ownership; avoid hiding important control
  flow behind vague abstractions.

## Streaming Workflow

Streaming Chat Completions are useful when latency perception matters. Instead
of waiting for the entire response, the caller receives chunks and can display
content as it arrives.

The core workflow is:

1. Create an OpenAI client from environment configuration.
2. Send developer and user messages with streaming enabled.
3. Iterate over stream chunks.
4. Accumulate content deltas into a final message.
5. Track stream metadata such as usage, finish reason, chunk count, and time to
   first token.
6. Add safeguards: errors, logging, retries, configuration, refactoring, and
   event callbacks.

### `streams/01-simple.py`

Represents the smallest useful streaming request.

Why it matters:

- Shows how to iterate over chunks.
- Accumulates content deltas into one final assistant message.
- Captures final usage and response metadata from the stream.

What to look out for:

- Streaming chunks do not all contain content.
- Usage typically arrives separately from content chunks.
- Your application must decide whether to show partial content or only return
  the final accumulated answer.

### `streams/02-enhanced.py`

Adds practical safeguards and measurements to the simple stream.

Why it matters:

- Tracks total stream latency and time to first token.
- Counts all chunks and content-bearing chunks separately.
- Adds the same broad OpenAI SDK error categories as the standard enhanced
  example.

What to look out for:

- Time to first token is usually more useful for user experience than total
  stream duration.
- Chunk count is diagnostic data, not a stable product contract.
- Some stream failures can happen after partial content has already been seen.

### `streams/03-observability.py`

Adds logging to the streaming flow.

Why it matters:

- Makes stream performance inspectable after completion.
- Logs request ID, model, finish reason, usage, latency, time to first token,
  chunk counts, and content length.
- Keeps the returned value focused on the final accumulated content.

What to look out for:

- Logging every content chunk can be noisy and may expose sensitive data.
- Aggregate stream metrics are usually safer and more useful than raw content
  logs.

### `streams/04-resilience.py`

Adds explicit retry behavior to the streaming flow.

Why it matters:

- Mirrors the standard retry policy for transient OpenAI API failures.
- Uses bounded randomized exponential backoff.
- Logs when retry attempts are exhausted.
- Documents that partial stream output from failed attempts should be discarded.

What to look out for:

- Streaming retries are harder than standard retries because content may already
  have been emitted.
- If a retry starts a fresh request, the UI or caller must decide how to replace
  partial output.
- Transport-level stream interruptions may need separate handling depending on
  how the SDK surfaces them.

### `streams/05-configuration.py`

Moves streaming defaults into a validated configuration object.

Why it matters:

- Keeps model, prompt, stream mode, usage inclusion, timeout, retry, and logging
  settings together.
- Makes streaming assumptions explicit.
- Validates that the streaming example is actually configured to stream.

What to look out for:

- Do not bury stream behavior in scattered flags.
- Keep usage inclusion explicit so cost and token reporting are predictable.

### `streams/06-refactor.py`

Extracts helper functions from the configured streaming flow.

Why it matters:

- Separates message construction, stream collection, summary logging, error
  raising, and retry handling.
- Makes chunk-processing state easier to reason about.
- Keeps retry behavior isolated from stream parsing.

What to look out for:

- Stream state is easy to corrupt if content, usage, finish reason, and timing
  are updated in too many places.
- Refactoring should make the chunk loop clearer, not more abstract for its own
  sake.

### `streams/07-events.py`

Adds event callbacks to the streaming flow.

Why it matters:

- Emits content as it arrives while still returning the final accumulated answer.
- Gives callers a hook for retry events.
- Shows the shape needed for user interfaces, CLIs, progress displays, or other
  streaming consumers.

What to look out for:

- Event handlers should be treated as output adapters, not core request logic.
- A failed stream may already have emitted partial content.
- On retry, callers may need to clear, replace, or clearly mark partial output.

## Choosing A Starting Point

Use `standard/01-simple.py` when learning the API shape.

Use `standard/04-resilience.py` or `standard/06-refactor.py` as the starting
point for a synchronous script that needs operational safeguards.

Use `streams/01-simple.py` when learning chunk iteration.

Use `streams/07-events.py` as the starting point for a CLI or UI that should
display content while it is being generated.

## Operational Notes

Request IDs matter. Log them when handling errors so failed calls can be
investigated.

Usage matters. Capture it when available so cost and token behavior can be
observed over time.

Finish reasons matter. A response can finish normally, stop early, or be cut
off. Treat finish reason as part of the result, not just debug metadata.

Retries should be selective. Retry transient network, timeout, rate-limit,
conflict, and server-side failures. Do not retry malformed requests or invalid
credentials.

Streaming changes failure handling. Once partial content has been emitted, a
retry is not invisible to the caller. Design the user experience for that case.

## Current Limitations

The examples are standalone scripts, not a shared library API.

The README avoids inline code examples so the source files remain the single
place to study implementation details.

The test suite is currently minimal. It verifies the project scaffold but does
not yet test retry classification, configuration validation, or stream
summarization.
