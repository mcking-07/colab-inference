# colab-inference

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mcking-07/colab-inference/blob/main/notebooks/inference.ipynb)
[![vLLM](https://img.shields.io/badge/vLLM-0.36.0-orange)](https://docs.vllm.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](https://opensource.org/licenses/MIT)

Anthropic- and OpenAI-compatible open-weight LLM inference server on Google Colab behind a Cloudflare Named Tunnel.

## Overview

Google Colab handles GPU compute while your clients and coding agents stay local. [`notebooks/inference.ipynb`](./notebooks/inference.ipynb) runs vLLM on `127.0.0.1:11434` and exposes it through a Cloudflare Named Tunnel protected by `INFERENCE_API_KEY`.

Cell 1 defines `PRESET` (`code`, `chat`, or `security`) and `VRAM` (`auto`, `16`, `24`, `40`, or `80`). `CONFIG["model"]["id"]`, when set, bypasses presets; otherwise Cell 2 uses the pinned `VRAM` entry, or with `"auto"` picks the highest entry that fits GPU VRAM from `nvidia-smi`.

## Presets

- `code`: base models for coding agents and tool calling, served text-only (`--language-model-only`). Tiers use Qwen 3.5 9B, Gemma 4 26B-A4B, and Qwen 4 35B-A3B.
- `chat`: uncensored dense models for general chat and reasoning. Tiers use Qwen 3.5 9B, Qwen 3 14B, and Qwen 3.8 27B.
- `security`: uncensored models for authorized security research. Tiers use Qwen 3.5 9B, Qwen 3-VL 30B-A3B, and Qwen 4 35B-A3B.

The [Hugging Face collection](https://huggingface.co/collections/mcking-07/colab-inference-presets) lists all 11 preset checkpoints. Check `PRESETS` in Cell 1 of [`notebooks/inference.ipynb`](./notebooks/inference.ipynb) for the exact per-tier (`16`, `24`, `40`, `80` GB) settings. To run another vLLM-compatible Hugging Face checkpoint, such as [`pewdsiepie/Ajax-9B-GPTQ-Int4`](https://huggingface.co/pewdsiepie/Ajax-9B-GPTQ-Int4), edit a preset or set `CONFIG["model"]["id"]` in Cell 1.

## Setup

1. Create a Cloudflare Named Tunnel routing your hostname to `http://localhost:11434`.
2. Open [`notebooks/inference.ipynb`](https://colab.research.google.com/github/mcking-07/colab-inference/blob/main/notebooks/inference.ipynb) in Google Colab and select a GPU runtime.
3. Add `CF_TUNNEL_TOKEN`, `INFERENCE_API_KEY`, and optionally `HF_TOKEN` (for gated models) to Colab Secrets with Notebook access enabled.
4. Pick `PRESET` and `VRAM` in Cell 1, or set `CONFIG["model"]["id"]` along with `max_model_len`, `tool_call_parser`, and (for reasoning models) `reasoning_parser`, then run all cells.
5. Copy `.env.example` to `.env`, run `chmod 600 .env`, and fill in `INFERENCE_BASE_URL` and `INFERENCE_API_KEY`.

## Usage

[`scripts/check.py`](./scripts/check.py) uses only the Python standard library and reads `.env`:

```sh
./scripts/check.py models                 # list served models
./scripts/check.py chat                   # chat completion (--api openai|anthropic, --prompt)
./scripts/check.py tools --api anthropic  # verify structured tool calling
```

Global flags (`--base-url`, `--api-key`, `--model`, `--timeout`) go before the subcommand, for example `./scripts/check.py --model X chat`.

### Coding Agents

Examples below assume the 24 GB `code` preset (`cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`, 65,536 context; run `./scripts/check.py models` for the active ID).

Export only the client variables (never `CF_TUNNEL_TOKEN`) before starting an agent:

```sh
source .env
export INFERENCE_BASE_URL INFERENCE_API_KEY
```

Claude Code expects the root URL without `/v1`, `ANTHROPIC_AUTH_TOKEN` (`ANTHROPIC_API_KEY` sends `x-api-key`, which vLLM rejects with 401), and explicit context/output limits:

```sh
ANTHROPIC_BASE_URL="${INFERENCE_BASE_URL%/v1}" \
ANTHROPIC_AUTH_TOKEN="$INFERENCE_API_KEY" \
ANTHROPIC_DEFAULT_HAIKU_MODEL="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit" \
ANTHROPIC_DEFAULT_SONNET_MODEL="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit" \
ANTHROPIC_DEFAULT_OPUS_MODEL="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit" \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536 \
CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384 \
claude --model "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit"
```

Merge into OpenCode (`~/.config/opencode/opencode.json`), then run `opencode --model colab/cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`:

```json
{
  "provider": {
    "colab": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "{env:INFERENCE_BASE_URL}",
        "apiKey": "{env:INFERENCE_API_KEY}"
      },
      "models": {
        "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit": {
          "name": "Gemma 4 26B A4B (Colab)",
          "limit": {
            "context": 65536,
            "output": 16384
          }
        }
      }
    }
  }
}
```

Merge into Pi (`~/.pi/agent/models.json` or `$PI_CODING_AGENT_DIR/models.json`; replace `baseUrl` with your endpoint):

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "colab": {
      "baseUrl": "https://inference.example.com/v1",
      "api": "openai-completions",
      "apiKey": "${INFERENCE_API_KEY}",
      "models": [
        {
          "id": "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
          "reasoning": true,
          "contextWindow": 65536,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```

## Notes

- Keep both the model ID and context limits in your agent config in sync with the active `PRESET` and `VRAM` (or `CONFIG["model"]["id"]`).
- Disconnect and delete the Colab runtime when you finish so idle sessions do not burn compute units.

## Contributing

Before opening a pull request, run `ruff format --check .`, `ruff check .`, and `npx markdownlint-cli '**/*.md'`.

## License

[MIT](./LICENSE)
