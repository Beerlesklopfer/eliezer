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

It speaks the Anthropic Messages API as well as the OpenAI API, and its management API has the shape of LM Studio 0.4, so existing integrations keep working. The full interface: [API reference](https://github.com/Beerlesklopfer/eliezer/blob/main/docs/wiki/API.md).

## How it works {#how}

- **One state owner.** A single supervisor task changes the state; HTTP handlers send it messages. All decisions – what fits, what to evict, what waits – are pure functions without I/O, tested without a GPU.
- **Memory you can trust.** Each model's needs (weights, KV cache for the chosen context and parallelism, image projector) are computed from the GGUF header; the usage measured after a load takes precedence next time.
- **The right engine for each kind.** Language models run in the process through llama.cpp. [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), [audio.cpp](https://github.com/0xShug0/audio.cpp) and [whisper.cpp](https://github.com/ggml-org/whisper.cpp) run as child processes – started without a shell, with a cleared environment, stopped again when idle.
- **GPU priority.** While an image model is loaded or waiting, language models set to `device = "auto"` move to the CPU instead of evicting it, and come back when the GPU is free.
- **Streaming audio.** Long texts are read in passages and streamed as WAV, PCM or MP3, so playback starts before the text is finished.

```bash
echo "Good morning" | eliezer say --file - --voice anna | play -t wav -
eliezer speak --file chapter.txt --voice anna --format mp3 -o chapter.mp3
eliezer transcribe ~/Audio --recursive --out ~/Texts --language de
```

## Measured on real hardware {#measured}

One machine with an AMD Radeon RX 7900 XTX (24 GB, ROCm), checked through the service's own endpoints. Circumstances of each measurement: [status log](https://github.com/Beerlesklopfer/eliezer/blob/main/docs/wiki/Status.md).

| Task | Model | Result |
|---|---|---|
| Load, answer, unload a language model | Mistral | 1.53 s, 0.37 s, 0.03 s |
| Read a scanned invoice (vision) | olmOCR 2 7B, Qwen3.8 27B, Gemma 4 26B | all three read invoice number and total correctly |
| Language model on the CPU while an image model holds the GPU | Mistral | answered in 3 s, image model stayed loaded |
| Draw an image, 20 steps | Qwen Image 2.1 Q4_K_M | 13 s at 512×512, about 80 s at 1024×1024 |
| Compose a song | MiniMax Music 3 Q4_0 | 30 s of music in 2 min 32 s |
| Read a text aloud with a cloned voice | Chatterbox Q8_0 | 5 min 45 s of audio in 94 s, first sound after 0.9 s |
| Transcribe a German recording | Whisper large-v3-turbo | 53 min 48 s in about 50 s, 60× real time |
| Text → speech → text, 1 504 words | Chatterbox + Whisper | word error rate 0.8 % to 1.9 % |

## Safe to run as a service {#security}

- **Allowlist.** Only models listed in the configuration are loaded. Model names in requests are keys from that list, never paths; no request value reaches a command line or a shell unchecked.
- **Secrets stay secret.** API keys and the Hugging Face token live in files with mode 0600 or in the environment – never in logs, error messages or process arguments visible in `ps`.
- **Controlled downloads.** Only from allowed repositories, pinned to a commit and checked against SHA-256. Interrupted downloads resume.
- **Tests without hardware.** Close to 400 tests run without network and GPU, against stand-in backends that imitate the real ones, including their failures.

## Try it {#try}

Eliezer comes as a Debian package with the ROCm runtime and helper programs bundled, as a container image with Compose files for Docker and Podman, or built from source with Cargo. The model runtime is chosen at build time: `rocm`, `cuda`, `vulkan` or `cpu`. There are no prebuilt downloads yet; you build the package on your own machine.

Debian package:

```bash
git clone https://github.com/Beerlesklopfer/eliezer.git
cd eliezer
scripts/build-deb.sh
sudo apt install ./target/debian/eliezer_*_amd64.deb
```

Container with Podman:

```bash
podman-compose -f compose.yaml -f compose.podman.yaml up -d --build
```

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

Version 0.6.0, developed since October 2026. Everything in the tables above is implemented and was checked live – on one AMD card. CUDA builds and NVML measurement exist but have never run on a real NVIDIA card.

**If you have an NVIDIA card, another AMD generation, or want to try the Vulkan or CPU build:** a half-hour test and how to report the result are in [TESTING.md](https://github.com/Beerlesklopfer/eliezer/blob/main/TESTING.md).

Not a goal: clusters, user management, billing or a web interface. Permissions and billing belong to the client; Eliezer executes and reports facts.
