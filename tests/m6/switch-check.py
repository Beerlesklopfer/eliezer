"""What the GPU → CPU → GPU switch costs, against a running Eliezer (manual GPU test, not part of `cargo test`).

Usage: python3 -I tests/m6/switch-check.py BASE_URL CHAT_MODEL IMAGE_MODEL [--tokens N] [--size WxH]

A service with API keys needs the key in the environment (ELIEZER_API_KEY); it is never an argument.

CHAT_MODEL is a language model with `device = "auto"` and IMAGE_MODEL a diffusion model (`kind = "image"`), both from the
service's configuration. The check unloads both first, so other clients of the service should be idle for the few
minutes it takes. It sends the same prompt (temperature 0, fixed seed) in three phases and streams each answer:

1. GPU: the chat model alone on the GPU.
2. CPU: an image is being drawn, the image model holds the GPU, the chat model answers on the CPU.
3. Back: the image model is unloaded, the chat model moves back to the GPU with its next request.

In each phase the first request pays for the switch (load on the new device), a second one shows the warm speed. For
each request it prints the device, the context the model runs with (its configured default, the same on both devices),
the time to the first token, tokens per second while generating, and the total.
It ends with `PASS` if every phase answered on the expected device, else `FAIL` and the reason.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

PROMPT = "Write one paragraph about the history of the bicycle."


def headers() -> dict:
    out = {"Content-Type": "application/json"}
    if os.environ.get("ELIEZER_API_KEY"):
        out["Authorization"] = "Bearer " + os.environ["ELIEZER_API_KEY"]
    return out


def call(base: str, path: str, body=None, timeout: float = 600) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data, headers(), method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        try:
            return error.code, json.load(error)
        except ValueError:
            return error.code, {}


def device_of(base: str, key: str) -> tuple[str, str]:
    _, status = call(base, "/api/v1/status")
    for model in status.get("models", []):
        if model["key"] == key:
            return model["state"], model.get("device", "?")
    return "missing", "?"


def wait_for(base: str, key: str, states: set, seconds: float = 300) -> str:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        state, _ = device_of(base, key)
        if state in states:
            return state
        time.sleep(0.2)
    return device_of(base, key)[0]


def context_of(base: str, key: str) -> int:
    _, listing = call(base, "/api/v1/models")
    for model in listing.get("models", []):
        if model.get("key") == key:
            for instance in model.get("loaded_instances", []):
                return instance.get("config", {}).get("context_length", 0)
    return 0


def ask(base: str, model: str, tokens: int) -> dict:
    """Streams one answer; times measured on the client."""
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": tokens,
            "temperature": 0, "seed": 42, "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers())
    start = time.monotonic()
    first = None
    usage = {}
    pieces = 0
    with urllib.request.urlopen(request, timeout=1800) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                if choice.get("delta", {}).get("content"):
                    pieces += 1
                    if first is None:
                        first = time.monotonic()
    end = time.monotonic()
    generated = usage.get("completion_tokens") or pieces
    first = first or end
    speed = (generated - 1) / (end - first) if generated > 1 and end > first else 0.0
    return {"ttft": first - start, "total": end - start, "tokens": generated, "speed": speed}


def describe(base: str, key: str) -> str:
    _, listing = call(base, "/api/v1/models")
    for model in listing.get("models", []):
        if model.get("key") == key:
            quant = (model.get("quantization") or {}).get("name", "?")
            return f"{key} ({model.get('architecture', '?')}, {model.get('params_string', '?')}, {quant})"
    return f"{key} (not in the model list)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("base")
    parser.add_argument("chat")
    parser.add_argument("image")
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--size", default="512x512")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    print("chat model: ", describe(base, args.chat), f"{args.tokens} tokens, temperature 0")
    print("image model:", describe(base, args.image), f"size {args.size}")
    print("prompt:     ", PROMPT)
    failures = []
    rows = []

    def measure(phase: str, expected: str, note: str):
        result = ask(base, args.chat, args.tokens)
        _, device = device_of(base, args.chat)
        result["context"] = context_of(base, args.chat)
        rows.append((phase, note, device, result))
        print(f"{phase:<6} {note:<26} device={device:<4} context {result['context']:<6} first token {result['ttft']:6.2f} s  "
              f"{result['speed']:6.1f} tokens/s  {result['tokens']:4d} tokens in {result['total']:6.2f} s")
        if device != expected:
            failures.append(f"{phase} ({note}): answered on {device}, expected {expected}")

    for key in (args.chat, args.image):
        call(base, "/api/v1/models/unload", {"instance_id": key})
    for key in (args.chat, args.image):
        wait_for(base, key, {"unloaded"}, 120)

    # 1. The chat model alone on the GPU.
    status, loaded = call(base, "/api/v1/models/load", {"model": args.chat})
    if status != 200:
        print("FAIL: the chat model did not load:", status, loaded.get("error", loaded))
        return 1
    print(f"load on the GPU: {loaded.get('load_time_seconds', 0):.2f} s")
    measure("GPU", "gpu", "first request")
    measure("GPU", "gpu", "warm")

    # 2. An image is drawn; the image model takes the GPU and the chat model answers on the CPU.
    image_result = {}

    def draw():
        begin = time.monotonic()
        code, _ = call(base, "/v1/images/generations",
                       {"model": args.image, "prompt": "a red bicycle in front of a white wall", "n": 1,
                        "size": args.size, "response_format": "b64_json", "seed": 42}, timeout=1800)
        image_result.update(status=code, seconds=time.monotonic() - begin)

    drawing = threading.Thread(target=draw)
    drawing.start()
    wait_for(base, args.image, {"loading", "loaded"}, 120)
    measure("CPU", "cpu", "first request, image busy")
    measure("CPU", "cpu", "warm, image model loaded")
    drawing.join()
    print(f"image: status {image_result.get('status')} after {image_result.get('seconds', 0):.1f} s, "
          f"drawn beside the chat requests")
    if image_result.get("status") != 200:
        failures.append(f"image request answered {image_result.get('status')}")

    # 3. The image model is unloaded; the chat model moves back to the GPU with its next request.
    begin = time.monotonic()
    call(base, "/api/v1/models/unload", {"instance_id": args.image})
    wait_for(base, args.image, {"unloaded"}, 120)
    print(f"unload of the image model: {time.monotonic() - begin:.2f} s")
    measure("Back", "gpu", "first request after unload")
    measure("Back", "gpu", "warm")

    gpu = rows[1][3]
    cpu = rows[3][3]
    print()
    print("| Phase | Request | Device | Context | First token | Tokens/s |")
    print("|---|---|---|---|---|---|")
    for phase, note, device, result in rows:
        print(f"| {phase} | {note} | {device} | {result['context']} | {result['ttft']:.2f} s | {result['speed']:.1f} |")
    print()
    print(f"switch to the CPU (first CPU answer minus warm CPU answer, first token): "
          f"{rows[2][3]['ttft'] - cpu['ttft']:.2f} s")
    print(f"switch back to the GPU (first answer after unload minus warm GPU answer, first token): "
          f"{rows[4][3]['ttft'] - rows[5][3]['ttft']:.2f} s")
    if cpu["speed"]:
        print(f"speed on the CPU: {cpu['speed'] / gpu['speed'] * 100:.0f} % of the GPU")
    if failures:
        print("FAIL:", "; ".join(failures))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
