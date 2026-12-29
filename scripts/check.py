#!/usr/bin/env python3
import argparse, http.client, json, os, sys, time, urllib.error, urllib.request
from pathlib import Path

_TIMEOUT = 60
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
_APIS = ("anthropic", "openai")


class CheckError(Exception):
  pass


def _unquote(value):
  if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
    return value[1:-1]

  return value


def _load_env_from(path):
  if not path.is_file():
    return

  try:
    lines = path.read_text(encoding="utf-8").splitlines()
  except (OSError, UnicodeDecodeError) as error:
    raise CheckError(f"failed to read [{path}]: {error}") from error

  for raw in lines:
    line = raw.strip()

    if line.startswith("export "):
      line = line[7:].strip()

    if not line or line.startswith("#") or "=" not in line:
      continue

    key, value = line.split("=", 1)
    key = key.strip()

    if not key:
      continue

    if not os.environ.get(key):
      os.environ[key] = _unquote(value.strip())


def _config_for(args):
  _load_env_from(_ENV_FILE)

  base_url = (args.base_url or os.environ.get("INFERENCE_BASE_URL", "")).strip().rstrip("/")
  api_key = (args.api_key or os.environ.get("INFERENCE_API_KEY", "")).strip()
  missing = []

  if not base_url or base_url == "https://inference.example.com/v1":
    missing.append("INFERENCE_BASE_URL")

  if not api_key or api_key == "replace-with-your-inference-api-key":
    missing.append("INFERENCE_API_KEY")

  if missing:
    raise CheckError(f"{', '.join(missing)} not set")
  if not base_url.startswith(("http://", "https://")):
    raise CheckError(f"invalid base url [{base_url}]")

  root_url = base_url.removesuffix("/v1")
  return {"base_url": base_url, "root_url": root_url, "api_key": api_key, "model": args.model, "timeout": args.timeout}


def _request(url, api_key, timeout, payload=None, headers=None):
  request_headers = {"Authorization": f"Bearer {api_key}", "User-Agent": "colab-inference/1.0", **(headers or {})}
  data = None

  if payload is not None:
    request_headers["Content-Type"] = "application/json"
    data = json.dumps(payload).encode("utf-8")

  started = time.perf_counter()

  try:
    request = urllib.request.Request(url, data=data, headers=request_headers)

    with urllib.request.urlopen(request, timeout=timeout) as response:
      body = response.read().decode("utf-8", errors="replace")
  except urllib.error.HTTPError as error:
    try:
      detail = error.read().decode("utf-8", errors="replace").strip()
    except (http.client.HTTPException, OSError):
      detail = ""

    raise CheckError(f"api error {error.code}: {detail}") from error
  except (http.client.HTTPException, OSError, ValueError) as error:
    raise CheckError(f"failed to reach [{url}]: {error}") from error

  elapsed = round(time.perf_counter() - started, 2)

  try:
    return json.loads(body), elapsed
  except json.JSONDecodeError as error:
    raise CheckError(f"invalid json response from [{url}]") from error


def _endpoint_for(config, api):
  if api == "anthropic":
    return f"{config['root_url']}/v1/messages", {"anthropic-version": "2023-06-01"}

  return f"{config['base_url']}/chat/completions", None


def _models(config):
  payload, elapsed = _request(f"{config['base_url']}/models", config["api_key"], config["timeout"])

  if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
    raise CheckError("unexpected [/models] response shape")

  models = [entry["id"] for entry in payload["data"] if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]]
  return {"latency_seconds": elapsed, "models": models}


def _resolve_model(config):
  if config["model"]:
    return config["model"]

  models = _models(config)["models"]

  if not models:
    raise CheckError("no models available on endpoint")

  return models[0]


def _message_for(response):
  choices = response.get("choices")

  if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
    raise CheckError("unexpected [openai] response shape")

  message = choices[0].get("message")

  if not isinstance(message, dict):
    raise CheckError("unexpected [openai] response shape")

  return message


def _extract_reply(response, api):
  if not isinstance(response, dict):
    raise CheckError(f"unexpected [{api}] response shape")

  if api == "anthropic":
    blocks = response.get("content")

    if not isinstance(blocks, list):
      raise CheckError("unexpected [anthropic] response shape")

    return "".join(block.get("text", "") for block in blocks if isinstance(block, dict) and block.get("type") == "text").strip()

  content = _message_for(response).get("content")
  return content.strip() if isinstance(content, str) else ""


def _extract_tool_calls(response, api):
  if not isinstance(response, dict):
    raise CheckError(f"unexpected [{api}] response shape")

  if api == "anthropic":
    blocks = response.get("content")

    if not isinstance(blocks, list):
      raise CheckError("unexpected [anthropic] response shape")

    return [block for block in blocks if isinstance(block, dict) and block.get("type") == "tool_use"]

  calls = _message_for(response).get("tool_calls")
  return calls if isinstance(calls, list) else []


def _chat(config, model, api, prompt):
  url, headers = _endpoint_for(config, api)
  payload = {"model": model, "messages": [{"role": "user", "content": prompt}], **({"max_tokens": 1024} if api == "anthropic" else {})}

  response, elapsed = _request(url, config["api_key"], config["timeout"], payload, headers=headers)
  reply = _extract_reply(response, api)

  if not reply:
    raise CheckError(f"empty completion response from [{api}]")

  return {"api": api, "model": model, "latency_seconds": elapsed, "usage": response.get("usage"), "reply": reply}


def _tools(config, model, api):
  url, headers = _endpoint_for(config, api)
  parameters = {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}
  base = {"name": "ping", "description": "Return a pong for a target name"}
  tool = {**base, "input_schema": parameters} if api == "anthropic" else {"type": "function", "function": {**base, "parameters": parameters}}

  prompt = "Call the ping tool with target set to colab."
  payload = {"model": model, "tools": [tool], "messages": [{"role": "user", "content": prompt}], **({"max_tokens": 1024} if api == "anthropic" else {"tool_choice": "auto"})}

  response, elapsed = _request(url, config["api_key"], config["timeout"], payload, headers=headers)
  calls = _extract_tool_calls(response, api)

  if not calls:
    raise CheckError(f"model did not emit structured tool calls for [{api}]")

  return {"api": api, "model": model, "latency_seconds": elapsed, "tool_calls": calls}


def main():
  parser = argparse.ArgumentParser(description="Verify an Anthropic- and OpenAI-compatible inference endpoint")
  parser.add_argument("--base-url", help="Override INFERENCE_BASE_URL")
  parser.add_argument("--api-key", help="Override INFERENCE_API_KEY")
  parser.add_argument("--model", help="Override auto-detected model ID from /models")
  parser.add_argument("--timeout", type=int, default=_TIMEOUT, help="HTTP request timeout in seconds")

  subparsers = parser.add_subparsers(dest="command", required=True)
  subparsers.add_parser("models", help="List available models from /v1/models")

  chat_parser = subparsers.add_parser("chat", help="Send a chat completion")
  chat_parser.add_argument("--api", choices=list(_APIS), default="openai", help="Protocol to test")
  chat_parser.add_argument("--prompt", default="Reply with OK.", help="User prompt to send")

  tools_parser = subparsers.add_parser("tools", help="Verify structured tool calling")
  tools_parser.add_argument("--api", choices=list(_APIS), default="openai", help="Protocol to test")

  args = parser.parse_args()

  try:
    config = _config_for(args)
    print(f"[~] checking [{config['base_url']}] command [{args.command}]", file=sys.stderr)

    commands = {
      "models": lambda: {"base_url": config["base_url"], **_models(config)},
      "chat": lambda: _chat(config, _resolve_model(config), args.api, args.prompt),
      "tools": lambda: _tools(config, _resolve_model(config), args.api),
    }
    result = commands[args.command]()
  except CheckError as error:
    print(f"[!] error: {error}", file=sys.stderr)
    sys.exit(1)

  print(json.dumps(result, indent=2))
  print(f"[+] checked [{config['base_url']}] command [{args.command}]", file=sys.stderr)


if __name__ == "__main__":
  main()
