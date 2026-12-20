---
title: "Eliezer"
---

## The problem {#problem}

A home server usually has one GPU with 16 or 24 GB of memory. A chat model, an image model, a speech recogniser and a voice model will not all fit at once, and a desktop application with a window is a poor fit for a service in the basement.

Eliezer treats GPU memory as a budget. It knows how much memory each model needs, measures what the card really uses, evicts idle models by priority, queues requests that have to wait, and moves language models to the CPU while an image model is using the GPU. It was built to replace LM Studio as the model server of the self-hosted family AI system [MultiGPT](https://github.com/Beerlesklopfer/multi-gpt), and it works with any client that speaks these interfaces – for example [ElageR](https://elager.bernau.family/), the electronics inventory, or Claude Code against local models.

The name comes from Eliezer, the servant of Abraham who managed the household and carried out his errands.

## What it serves {#serves}

| Kind | Endpoint | Command line |
|---|---|---|
| Chat, completion, embeddings, vision | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages` | `eliezer run` |
| Images, generation and editing | `/v1/images/generations`, `/v1/images/edits` | – |
| Music from lyrics and a description | `/v1/audio/speech` with a music model | – |
| Speech synthesis, voice cloning, streaming | `/v1/audio/speech`, `/v1/audio/voices` | `eliezer speak`, `eliezer voices` |
| Speech recognition | `/v1/audio/transcriptions` | `eliezer transcribe` |
| Models and memory | `/v1/models`, `/api/v1/models/…`, `/api/v1/status` | `ls`, `ps`, `load`, `unload`, `status` |
| Models from Hugging Face | `/api/v1/hub/…`, `/api/v1/models/download` | `search`, `get`, `download` |

It speaks the Anthropic Messages API as well as the OpenAI API, and its management API has the shape of LM Studio 0.4, so existing integrations keep working. The full interface: [API reference](https://github.com/Beerlesklopfer/eliezer/wiki/API).

## How it works {#how}

- **One state owner.** A single supervisor task changes the state; HTTP handlers send it messages. All decisions – what fits, what to evict, what waits – are pure functions without I/O, tested without a GPU.
- **Memory you can trust.** Each model's needs (weights, KV cache for the chosen context and parallelism, image projector) are computed from the GGUF header; the usage measured after a load takes precedence next time.
- **The right engine for each kind.** Language models run in the process through llama.cpp. [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), [audio.cpp](https://github.com/0xShug0/audio.cpp) and [whisper.cpp](https://github.com/ggml-org/whisper.cpp) run as child processes – started without a shell, with a cleared environment, stopped again when idle.
- **GPU priority.** While a diffusion model is loaded or waiting, language models set to `device = "auto"` move to the CPU instead of evicting it. Speech recognition, speech synthesis and music models keep that priority only while they are in use: two minutes after their last job they give the GPU back, so a voice conversation does not reload the language model on every turn. A language model on the CPU moves back to the GPU with its next request once nothing has priority there.
- **Models larger than the card.** For mixture-of-experts models, `cpu_moe_layers` keeps the expert weights of the first layers in system memory and the rest on the GPU, so Qwen4 35B-A3B (23.7 GB) runs on a 24 GB card. The share in system memory counts against the RAM budget like everything else.
- **Streaming audio.** Long texts are read in passages and streamed as WAV, PCM or MP3, so playback starts before the text is finished.

```bash
echo "Good morning" | eliezer say --file - --voice anna | play -t wav -
eliezer speak --file chapter.txt --voice anna --format mp3 -o chapter.mp3
eliezer transcribe ~/Audio --recursive --out ~/Texts --language de
```

## Measured on real hardware {#measured}

One machine with an AMD Radeon RX 7900 XTX (24 GB, ROCm), checked through the service's own endpoints. Circumstances of each measurement: [status log](https://github.com/Beerlesklopfer/eliezer/wiki/Status).

| Task | Model | Result |
|---|---|---|
| Load, answer, unload a language model | Mistral | 1.53 s, 0.37 s, 0.03 s |
| Read a scanned invoice (vision) | olmOCR 2 7B, Qwen3.8 27B, Gemma 4 26B | all three read invoice number and total correctly |
| The same prompt on the GPU, on the CPU while an image is drawn, and back on the GPU | Mistral 7B Instruct v0.3 Q4_K_M, context 32 768, 200 tokens; FLUX.2 klein 4B at 512×512 | GPU about 125 tokens/s; CPU 11 to 13.5 tokens/s, about a tenth; the switch to the CPU adds 0.9 to 1.3 s to the first token, the way back 0.7 to 1.6 s ([check](https://github.com/Beerlesklopfer/eliezer/blob/main/tests/m6/switch-check.py)) |
| Mixture-of-experts model larger than the card, experts of 8 layers in RAM | Qwen4 35B-A3B UD-Q4_K_M | loaded in 5.2 s, about 55 tokens/s, 21.3 GB on the GPU |
| Draw an image, 20 steps | Qwen Image 2.1 Q4_K_M | 13 s at 512×512, about 80 s at 1024×1024 |
| Compose a song | MiniMax Music 3 Q4_0 | 30 s of music in 2 min 32 s |
| Read a text aloud with a cloned voice | Chatterbox Q8_0 | 5 min 45 s of audio in 94 s, first sound after 0.9 s |
| Transcribe a German recording | Whisper large-v3-turbo | 53 min 48 s in 49 to 53 s, about 60× real time |
| Text → speech → text, 1 504 words | Chatterbox + Whisper | word error rate 0.8 % to 1.9 % |

## Safe to run as a service {#security}

- **Allowlist.** Only models listed in the configuration are loaded. Model names in requests are keys from that list, never paths; no request value reaches a command line or a shell unchecked.
- **Secrets stay secret.** API keys and the Hugging Face token live in files with mode 0600 or in the environment – never in logs, error messages or process arguments visible in `ps`.
- **Controlled downloads.** Only from allowed repositories, pinned to a commit and checked against SHA-256. Interrupted downloads resume.
- **Clear refusals.** Every load is planned against a memory budget. A model that does not fit even after evicting idle models is refused with `409 insufficient_memory`, naming the memory needed and free (on the CPU also the setting to raise, `[cpu] ram_budget_gb`); a pinned model that keeps an image model off the GPU is named in `409 blocked_by_pinned_model`. A request that waits longer than `queue_wait_secs` (120 s) gets `503` (`529` on the Anthropic API). If a backend fails to load a model, the request gets `502 backend_error`; the model is not loaded again for 30 s, and the next request after that tries again. The budget is planned, not enforced by the kernel: a size that is wrong can still overcommit the card or the RAM, which is why a size measured on the card takes precedence over the calculated one.
- **No silent hangs.** A request whose model makes no progress for 15 minutes (configurable) ends with 504 `stalled` instead of holding the client forever; long prompts and requests waiting behind busy ones are not mistaken for a stall.
- **Tests without hardware.** More than 400 tests run without network and GPU, against stand-in backends that imitate the real ones, including their failures.

## Try it {#try}

Eliezer comes as Debian packages from a signed APT repository, one package per GPU API: `eliezer-rocm` (AMD, with the ROCm runtime and the helper programs for images, music and speech bundled), `eliezer-cuda` (NVIDIA), `eliezer-vulkan` and `eliezer-cpu`. Each release on GitHub carries the repository; `apt upgrade` brings the next one.

```bash
sudo install -d /usr/share/keyrings
curl -fsSL https://eliezer.bernau.family/apt/eliezer-archive-keyring.gpg \
  | sudo tee /usr/share/keyrings/eliezer-archive-keyring.gpg >/dev/null
echo "deb [signed-by=/usr/share/keyrings/eliezer-archive-keyring.gpg] https://github.com/Beerlesklopfer/eliezer/releases/latest/download ./" \
  | sudo tee /etc/apt/sources.list.d/eliezer.list
sudo apt update
sudo apt install eliezer-rocm      # or eliezer-cuda, eliezer-vulkan, eliezer-cpu
```

Or build it yourself: `scripts/build-deb.sh [rocm|cuda|vulkan|cpu]` in a clone of the repository. A container image with Compose files for Docker and Podman exists as well, but it does not contain a model runtime yet.

First steps:

```bash
sudo eliezer --config /etc/eliezer/config.toml --import ~/.lmstudio/models --dry-run
sudo eliezer --new-key --name multigpt --save
eliezer search "qwen3 coder" --task llm --details
eliezer load qwen/qwen3-coder-30b --context 32768 --parallel 2
eliezer run qwen/qwen3-coder-30b "Explain mutexes in two sentences" --stats
eliezer ps
```

Requirements, the systemd service, containers, GPU access and keys: [installation guide](https://github.com/Beerlesklopfer/eliezer/blob/main/INSTALL.MD).

## Status and help wanted {#status}

Version 0.6.1, developed since October 2026. Everything in the tables above is implemented and was checked live – on one AMD card. On NVIDIA, a tester built Eliezer on an RTX 5060 Ti (16 GB, CUDA 13.2), and it passed the live check with a language model, NVML measurement included ([report](https://github.com/Beerlesklopfer/eliezer/issues/18)); image, speech and music models have not run on NVIDIA yet.

**If you have an NVIDIA card, another AMD generation, or want to try the Vulkan or CPU build:** a half-hour test and how to report the result are in [TESTING.md](https://github.com/Beerlesklopfer/eliezer/blob/main/TESTING.md).

Not a goal: clusters, user management, billing or a web interface. Permissions and billing belong to the client; Eliezer executes and reports facts.
