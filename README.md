# llm-bench

Benchmark token generation throughput (tok/s) on any OpenAI-compatible server, across prompt/context lengths.

## Quick Start

Install the CLI globally:

```bash
uv tool install git+https://github.com/eleqtrizit/llm-bench
```

Then run it against any OpenAI-compatible server:

```bash
llm-bench --model <model> <base_url>
```

## Install as a global CLI

```bash
uv tool install git+https://github.com/eleqtrizit/llm-bench
```

Or from a local checkout:

```bash
uv tool install .
```

To upgrade an existing install to the latest version:

```bash
uv tool upgrade llm-bench
```

If the upgrade does not pick up changes, uninstall and reinstall:

```bash
uv tool uninstall llm-bench
uv tool install git+https://github.com/eleqtrizit/llm-bench
```

This puts `llm-bench` on your PATH. You can also run it without installing:

```bash
uvx git+https://github.com/eleqtrizit/llm-bench --model <model> <base_url>
```

## Usage

Before measuring, the tool sends two short zero-context warmup requests so the
server has the model fully loaded.

Measured runs stream their response. When the server is SGLang with
`--enable-metrics` or vLLM with request stats logging left enabled, the tool
snapshots `/metrics` before and after each single-request run and reports
prefill and decode tok/s from the server's own counters (TTFT, end-to-end
latency, prompt and generation token counters). The engine is detected from
`owned_by` on `/v1/models`, with a `/metrics` sniff as a fallback, and the
matching `sglang:` or `vllm:` metric family is used.
When the server is TensorFold (detected by `owned_by: "tensorfold"` on
`/v1/models`), the rates come from the engine's own telemetry block attached
to each response (`prefill_s`, `decode_s`), and each row also shows the
speculative draft acceptance rate (`draft=NN%`).
When the server is Flare (detected from the `flare` metadata block on
`/v1/models` or `flare_` counters on `/metrics`), `/metrics` polling is skipped
and the rates and speculative draft acceptance come directly from the response
`timings` block.
Otherwise it autodetects the best client-side phase-rate source per run:
llama.cpp-style `timings` counters from the final chunk when
present (including speculative draft acceptance when reported), otherwise
time-to-first-token (which includes reasoning tokens on
thinking models). Generation tok/s always counts first token to last. Rows
marked with an asterisk used chunk-counted tokens because the server sent no
usage object, so treat them as approximate.

Each run's filler context is drawn independently from a vocabulary of over 800
distinct words, so no two requests share token prefixes long enough for
server-side prompt or KV-cache reuse and disk-backed n-gram embedding caches
are not artificially saturated.

```bash
llm-bench --model qwen2.5-7b-instruct http://127.0.0.1:8080
```

If you omit `--model`, the tool queries the server's `/v1/models` endpoint and
shows a numbered menu to pick from:

```bash
llm-bench http://127.0.0.1:8080
```

If you omit `--ctx`, the tool shows a multi-select menu. Move with the arrow
keys, toggle options with the spacebar, and press Enter to start. The preset
options are 2, 8, 32, 64, 128, and 200 (kilotokens). Pass `--ctx` to skip the
menu:

```bash
llm-bench http://127.0.0.1:8080 --ctx 2,8,16
```

The `--task` flag picks what the model generates. The built-in tasks are
`code` (Write a Python Snake game) and `prose` (Write me a poem about Agents
and LLMs). If you omit `--task`, a multi-select
menu opens with the same spacebar controls; you must select at least one:

```bash
llm-bench http://127.0.0.1:8080 --ctx 2,8 --task code,prose
```

The `--parallel` flag sets how many threads, meaning simultaneous requests,
each run uses. The allowed levels are 1, 2, 4, 8, and 16, comma-separated to
sweep several levels in one run. Every run reports one row with its thread
count in the `threads` column: token counts are totaled across threads, and
prefill and tok/s are batch-level rates measured over wall-clock windows.
Prefill and tok/s partition the batch's shared wall-clock token timeline
into prefill and decode time, so prefill pauses and multi-wave queuing are
not double-counted across phases. Prefill is total prompt tokens divided by
batch prefill time, and tok/s is total decode tokens divided by batch decode
time. Summing per-request rates overstates throughput because each request's
time to first token includes time spent queued behind other prompts.
Multithreaded rows use client-side timing because the single-request
server-metrics path cannot attribute its per-request deltas to a batch.
Omit the flag on a terminal and a multi-select menu opens with the same
spacebar controls as the context menu; only level 1 starts selected, so
pressing enter alone runs the classic single-request benchmark. Without a
terminal, omitting the flag also means a single request:

```bash
llm-bench http://127.0.0.1:8080 --ctx 2,8 --task code --parallel 1,2,4,8,16
```

Options:

| Option | Description |
| --- | --- |
| `--model` | Model name as served by the endpoint (optional; omit to pick interactively from `/v1/models`) |
| `BASE_URL` | Server base URL, for example `http://127.0.0.1:8080`. A trailing `/v1` is accepted, and `/v1` is probed if the bare URL does not answer (required) |
| `--ctx` | Comma-separated context sizes in kilotokens, minimum 2, for example `2,8,16` (optional; omit to pick from the interactive menu) |
| `--task` | Comma-separated generation tasks (`code`, `prose`; optional; omit to pick from the interactive menu) |
| `--parallel` | Comma-separated threads per run, each one of 1, 2, 4, 8, 16, for example `1,2,4,8,16`; every level runs each context/task combination with that many simultaneous requests and reports one row with batch-level prefill and tok/s (optional; omit to pick from the interactive menu, or for single-request runs when no terminal is attached) |
| `--gen-tokens` | Max tokens generated per run (default `256`) |
| `--timeout` | Request timeout in seconds (default `600`) |

Example output:

```text
llm-bench: http://127.0.0.1:8080  model=qwen2.5-7b-instruct
gen_tokens=256, one run per context size

     ctx task      prompt_tok    gen_tok    prefill tok/s        tok/s
----------------------------------------------------------------------
      8k code            6160        256          4520.31       178.40
      8k prose           6201        180          4108.83       165.12

```

## Development

```bash
make install   # uv sync (creates .venv)
make test      # pytest
make lint      # compileall + flake8 + mypy
make format    # autopep8
make run       # run the CLI in the venv
```

## Uninstall

```bash
uv tool uninstall llm-bench
```
