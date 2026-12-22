# Runtime Requirements

Target hardware: at least 8 GB VRAM; larger models need correspondingly more memory.

## Mandatory requirements (must-haves)

| Area | Requirement |
|---|---|
| Operating system | Linux with a working GPU driver |
| Graphics card | An NVIDIA or AMD GPU with at least 8 GB VRAM; model, quantization and context fit into the available memory budget |
| GPU runtime | Acceleration matching the chosen backend: CUDA for NVIDIA, verified ROCm/HIP or Vulkan support for AMD |
| Device access | The service user can access the GPU; on AMD the required DRM devices and, for ROCm/HIP, additionally `/dev/kfd`. Groups and ACLs must allow this access |
| Container operation | When using Docker/Podman, GPU devices and required driver libraries are available in the container |
| Model store | Own, configurable directory for all model components; in the container as a bind mount or persistent volume |
| Model inventory | Only configured models are loaded; required tokenizers, image projectors, text encoders and VAE are fully present |
| Memory management | Loaded models can be unloaded; the release of VRAM is measured |
| Secrets | Tokens and API keys come from protected files (0600) or the environment and do not appear in logs or process arguments |

## Permission management

Eliezer runs as its own unprivileged service user `eliezer`. For a
user installation the following requirements apply accordingly to the
executing user. The running service needs neither `root` nor `sudo`.
Setting up the user, groups and system directories is up to the administration.

| Resource | Required permissions |
|---|---|
| GPU devices | Access via the actual device groups or suitable ACLs. On AMD, `render` and possibly `video` are particularly relevant; ROCm/HIP additionally needs access to `/dev/kfd` |
| Configuration | Readable by the service, changeable only by the administration; all parent directories must be searchable |
| HF token and API key file | Owned by the executing service user, file mode `0600`; other users get no access |
| Model directory | Read and search for inference; additionally write for downloads and cache management |
| State directory `/var/lib/eliezer` | Read, write and search for the service, in particular for `pins.json` and `measured.json` |
| Runtime directory `/run/eliezer` | Writable by the service, in particular for PID files; provide at service start |
| Backend programs and libraries | Executable or readable by the service; not replaceable through HTTP requests |

Group memberships apply to the service process as actually started.
After a change, it must be restarted with the new groups.
The permissions of the logged-in user alone do not prove the permissions of a separately
set-up service user. Devices are not released blanket-wise to all users.

### API access and model selection

- If `server.api_keys_file` is set, the protected endpoints require a
  configured API key; `/healthz` remains reachable without authentication.
- Without a key file, the API is reachable without authentication. The configured
  bind address and network exposure determine who can reach it.
- Only models on the allowlist are executable. Model keys from requests
  are checked against this list; they do not grant arbitrary file access.
- User roles, individual model permissions and billing are managed by MultiGPT.
  The Eliezer API keys do not distinguish roles; whoever gets direct API access
  also gets access to the protected management endpoints.

### Container operation

The container process receives the required GPU devices and device groups.
UID/GID mapping, supplementary groups and, where applicable, ACLs must allow access to devices and mounted files even with
rootless Docker/Podman operation.
The check is made with the identity of the container process.

Configuration and secret files are mounted read-only.
Model and state volumes must have suitable permissions for the container identity;
the secret files must keep their restrictive access permissions.
Container operation should work without a privileged container.

### Native service operation

The systemd unit uses `User=eliezer`, the required device groups,
`NoNewPrivileges` and `ProtectSystem=strict`. Write access is limited specifically to
the model, state and runtime directories. A differing
model directory must be explicitly taken into account.

## Additionally when building from source

- Rust stable 1.88 or later with Cargo, edition 2024; rustfmt and Clippy for the project checks.
- The development libraries and GPU tools required for the chosen backend.
- CMake and a C/C++ compiler when building stable-diffusion.cpp or llama.cpp.

Concrete backend versions and supported GPU combinations are documented as supported only after a
confirmed build and model run. An installed library
or successful device detection alone is not sufficient for that.

## Hugging Face metadata API (probed 2026-10-20)

Checked against the live service with `curl`, without a token; used by the search (`eliezer-hub`).

- `GET https://huggingface.co/api/models?search=TEXT&filter=gguf&filter=license:LICENSE&pipeline_tag=TAG&sort=downloads&direction=-1&limit=N`
  answers a JSON array. Each item has `id` (`Organisation/Repository`), `downloads`, `likes`, `tags`
  (including `gguf` and `license:<tag>`), often `pipeline_tag` (`text-generation`, `image-text-to-text`,
  `text-to-image`, `feature-extraction`), `createdAt`. It lists no files.
- `GET https://huggingface.co/api/models/{org}/{repo}?blobs=true` answers an object with `sha` (the commit),
  `pipeline_tag`, `tags`, `gated` (`false` or a string), `downloads`, `gguf` (`architecture`, `total`,
  `totalFileSize`) and `siblings[]` with `rfilename`, `size` and `lfs.sha256`. `gguf.architecture` is
  missing for some repositories (the support is then reported as `unknown`).
- Seen: `lmstudio-community/olmOCR-2-7B-1025-GGUF` (architecture and license in the tags);
  `abenzerps/Qwen-Image-2.1-Uncensored-Quantized` (sha `7959e658915f52274897fb573ffeda49de8dc16b`,
  `gguf.architecture` = `qwen_image21`, files `text_encoders/…` and `vae/…`).
- Status codes handled: 401, 403 and 404 as not found, 429 as busy, others as an unexpected answer.

## stable-diffusion.cpp `sd-server` (checked 2026-10-20, commit b13a482)

Built with HIP for gfx1100 as in `tests/runtime/sdcpp/README.md` (`-DSD_HIPBLAS=ON`), run through Eliezer's own adapter.

- Start: `--diffusion-model FILE`, `--llm FILE` (text encoder; for Qwen Image the Qwen3-VL file), `--vae FILE`,
  `--listen-ip`, `--listen-port`, `--offload-to-cpu`, `--steps N`, `--cfg-scale F`, `--sampling-method NAME`,
  `--log-level warn`. The methods are those of `sd-server --help`.
- Ready: `GET /v1/models` answers 200 (3 s after the start with Qwen Image 2.1 and the weights in RAM).
- Draw: `POST /v1/images/generations` with `prompt`, `n`, `size` (`WIDTHxHEIGHT`) and `output_format` (`png`), answer
  `created`, `output_format` and `data[].b64_json`.
- Settings inside a prompt: `<sd_cpp_extra_args>{...}</sd_cpp_extra_args>` (documented in `examples/server/api.md`)
  sets native options per request; Eliezer removes the name from user prompts.
- Measured with Qwen Image 2.1 Q4_K_M, the int8 encoder and the bf16 VAE, 20 steps, cfg 4: 512x512 in 13 s,
  768x512 twice in 50 s, 1024x1024 in 80 s. The weights stay in RAM (idle VRAM +0.6 GB); the VRAM rose by 6.4 GB at most
  during 1024x1024. A child exits when it is killed and leaves no process behind after unloading or a stop of the service.
- FLUX.2 klein 4B (checked 2026-10-20, as `docs/flux2.md` of the commit describes): `--diffusion-model` the Q8_0 file of
  `leejet/FLUX.2-klein-4B-GGUF`, `--llm` `Qwen3-4B-Q8_0.gguf` of `unsloth/Qwen3-4B-GGUF`, `--vae`
  `split_files/vae/flux2-vae.safetensors` of `Comfy-Org/flux2-dev` (same size as the VAE of the gated
  `black-forest-labs/FLUX.2-dev`, but not gated), `--steps 4 --cfg-scale 1.0`. A fox at 1024x1024 took 12 s (2.4 s per step)
  on the RX 7900 XTX; the picture is sharp and matches the prompt. Fetched with `eliezer download` (hash verified).
- Editing (`POST /v1/images/edits`, multipart: `prompt`, `n`, `size`, `output_format`, `image[]`; checked 2026-10-20): both models
  edit with their normal start arguments, no extra option needed. FLUX.2 klein 4B (4 steps): a 1024x1024 fox made blue in
  27 s including the load. Qwen Image 2.1 UC Q4_K_M with the int8 encoder (20 steps, cfg 4): a 512x512 fox made blue in 35 s
  including the load; the safetensors encoder works for editing (the docs ask for `--llm_vision` only with a GGUF encoder).
- MOSS-Image-SFT (checked 2026-10-20, `docs/moss_image.md` of the commit): `--diffusion-model` `MOSS-Image-SFT-Q8_0.gguf` of
  `leejet/MOSS-Image-SFT-GGUF`, `--llm` `Qwen3.5-9B-Q4_K_M.gguf` of `unsloth/Qwen3.5-9B-GGUF`, `--vae` the FLUX.2 VAE (as
  for FLUX.2 klein), `--tokenizer` the `tokenizer/tokenizer.json` of `OpenMOSS-Team/MOSS-Image-SFT` (the external file is
  required: Qwen3.5 has another vocabulary than the embedded one; `extra.tokenizer`), `--cfg-scale 3.0`, default steps (20).
  A cat with a wooden sign "moss-image" at 1024x1024: the text is rendered correctly; 4 min 17 s including the load, 768x768 in
  2 min 21 s (warm), with the weights in RAM (`offload_to_cpu` default) and 10.6 GB VRAM in use. Two requests at once: the second
  waits inside the program and is answered after the first. Slower than Qwen Image 2.1 (80 s at 1024x1024): MOSS runs two
  passes per step (CFG) and a 9B text encoder.
- The server also offers an asynchronous native API (`/sdcpp/v1/img_gen`, `/jobs/{id}`, cancel); Eliezer does not use it yet.

## audio.cpp `audiocpp_server` (checked 2026-10-20, commit 18bba55)

Apache-2.0, ggml based, built with HIP for gfx1100 by `scripts/build-audiocpp.sh` (`--backend hip --model-set custom --models
minimax_music3 --target audiocpp_server`; the server is 223 MB). The model package is `audio-cpp/MiniMax-Music3-GGUF`
(MiniMax Music 3 community license; Q4_0 language model 6.0 GB, Q4_0 flow transformer 1.4 GB, Q8_0 RVQ depth decoder 0.7 GB,
condition encoder and vocoder 0.3 GB; 8.4 GB in all).

- Start: `audiocpp_server --config server.json --no-ui --log`. The JSON holds `host`, `port`, `backend` (`hip`), `device`,
  `lazy_load`, `max_loaded_models`, `ui`, `busy_timeout_ms` and `models` (`id`, `family = minimax_music3`, `path` = the package
  directory, `task = gen`, `mode = offline`, `session_options` with `minimax_music3.language_model_gguf`,
  `minimax_music3.rvq_depth_decoder_gguf`, `minimax_music3.flow_transformer_gguf` and `minimax_music3.mem_saver`,
  `default_request_options` with `num_inference_steps` and `guidance_scale`).
- Ready: `GET /v1/models` lists the model with `"loaded": true` (with `lazy_load = false`); `GET /health` answers at once.
- Compose: `POST /v1/audio/speech` with `model` (the entry's `id`), `input` (the music description; the program calls it the
  text), `response_format = "wav"` and `options` (`lyrics`, `duration_sec`, `seed`, `num_inference_steps`); the answer is the WAV
  file. `duration_sec` is a frame budget, not a hard length. Errors: `500` with `{"error": {"message", "type"}}` (for example a missing component file).
- The program runs one request per model at a time; a second request waits (`busy_timeout_ms = 0` switches the 5 minute limit of the program off).
- Measured on the Radeon RX 7900 XTX through the service: a 20 s song in 1 min 20 s including the load (3 s), the output is 44.1 kHz,
  16 bit, stereo; a warm 30 s song in 2 min 32 s (about 5 times real time, much slower than the 1.35 times of the CUDA numbers
  in the package's README); the weights sit in VRAM only while a stage needs them (`mem_saver`). The output is not silent and varies in
  loudness (checked by the sample values; not listened to). Stopping the service leaves no `audiocpp_server` process and no directory behind.


## whisper.cpp `whisper-server` (read and run 2026-10-30/31, tag v1.9.5)

MIT licensed, ggml based. The program is not installed on this machine and was not built, so nothing below was run against
the real binary. What was **verified** is what the source of `examples/server/server.cpp` and its README on the `master` branch of
`ggml-org/whisper.cpp` say on 2026-10-30 (read over HTTPS; the commit was not recorded, so pin one when the program is built).
What could **not be verified** is listed separately; the live check stays to do, as for audio.cpp (`cargo test -- --ignored` has no
such test yet).

Verified against the source:

- Routes: `POST /inference` (the path prefix can be changed with `--request-path`/`--inference-path`; the defaults are used),
  `POST /load` (swap the model; not used), `GET /health` (503 with a loading status while a model is being loaded, otherwise ready),
  `GET /` (a built-in HTML form; static files of the `--public` folder).
- `POST /inference` is `multipart/form-data`. `file` is required (a missing one is `400`); optional text fields include
  `response_format` (`json` default, `text`, `srt`, `vtt`, `verbose_json`), `language` (a code or `auto`; the default is `en`
  unless the program was started with `--language`), `prompt`, `temperature` (default 0) and `temperature_inc` (0.2),
  `no_language_probabilities`, `translate`, `detect_language`, `no_timestamps`, `offset_t`, `offset_n`, `duration`, `best_of`,
  `beam_size`, `vad` and more. Booleans are true for `true`, `1`, `yes`, `y`. The service sends only `response_format`,
  `no_language_probabilities`, `language`, `prompt` and `temperature`.
- `verbose_json` holds `task`, `language`, `duration`, `text` and `segments`, each with `id`, `text`, `tokens`, `words`,
  `temperature`, `avg_logprob`, `no_speech_prob`, and `start` and `end` in **seconds** (the program's centiseconds times 0.01).
  `json` holds only `text`; `text` is one line per segment; `srt` and `vtt` are subtitle files. The service asks for `verbose_json`
  every time and builds its own `json`, `text`, `srt` and `vtt`, because it needs the segment times to join the pieces of a long
  file; only `language` and `segments[].start/end/text/words` are read.
- Errors are JSON with an `error` key: `400` for a missing `file` or audio that cannot be read, `500` for a failed inference or a
  failed ffmpeg conversion, `499` when the client left. There is no "busy" answer: `/inference` and `/load` take one mutex, so
  requests run one at a time and the others wait. `/health` does not take the mutex.
- The HTTP port is opened only after the model is loaded (so connection refused until ready; the service polls `/health`).
- Arguments used: `-m/--model`, `--host` (a value ending in `.sock` selects a Unix socket; the service always passes
  `127.0.0.1`), `--port`, `-l/--language`, `-t/--threads`, `-ng/--no-gpu`, `-fa/--flash-attn` and `-nfa/--no-flash-attn`
  (flash attention is on by default), `-dev/--device` (GPU index, default 0; also the environment variable `WHISPER_ARG_DEVICE`),
  `--public`. Long forms are used. `--convert` makes the program start ffmpeg for uploads: **not used**; the README warns to
  run the server sandboxed and to sanitize uploads, which is why the service decodes the audio itself and sends only a WAV file of
  its own making.
- The program's request parser is not hardened against hostile input beyond that, so it listens on loopback only, runs with a
  cleared environment in a private directory, and gets nothing but the files the service wrote.

**Not verified (needs the binary):**

- That the program's WAV reader takes the service's file (16 kHz, mono, 16 bit PCM, 44-byte header, exact `data` size) without
  `--convert`. The README names 16 kHz WAV as the requirement; the reader is a separate module that was not read. If it refuses
  the file, `400` appears in the log and the fix is in `eliezer_speech::wav`.
- The body of `GET /health` when ready (the service only checks for a success status), and that `/health` exists in the
  revision that gets built.
- That an empty `language` falls back to the `--language` of the start; the service therefore always sends `language` itself
  (the request's, else the model's `extra.language`, else `auto`).
- The exact `language` text in `verbose_json` (a name such as `german` or a code); the service shows its own value when the request
  or the model named a language and the program's value only for `auto`.
- Speed, memory (`vram_gb = 2.0` of the example is an estimate for a large-v3-turbo q5_0 model, not a measurement) and the quality of
  the recommended German models. The choice between `cstr/whisper-large-v3-turbo-german-ggml` (`ggml-model-q5_0.bin`,
  Apache-2.0; first choice for German sermons), `primeline/whisper-large-v3-turbo-german` and `openai/whisper-large-v3-turbo`
  is made by a listening test with a real recording (word errors, names, real-time factor on the GPU and the CPU).

Build (from the README of whisper.cpp and the CMake options of ggml; not run here): `cmake -B build -DGGML_VULKAN=1` for Vulkan
(needs the Vulkan headers and `glslc`), `cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100` for AMD with HIP (older revisions
call the option `GGML_HIPBLAS`; ROCm development files are needed, the same as for audio.cpp), `-DGGML_CUDA=1` for NVIDIA, none
of them for the CPU. Then `cmake --build build -j --config Release --target whisper-server`; the binary is `build/bin/whisper-server`.
`scripts/build-whispercpp.sh` builds the tag v1.9.5 (`d2a764c`) with HIP for the installed card into `target/whispercpp` (the same way as
`scripts/build-audiocpp.sh`; nothing is installed). `scripts/build-deb.sh rocm` bundles the program as `/usr/libexec/<triplet>/eliezer/whisper-server` (`SKIP_WHISPERCPP=1` leaves it out); checked 2026-10-31: the package contains it, with the license text, and it was run from the installed package.

**Live check, 2026-10-30** (workstation with a Radeon RX 7900 XTX, gfx1100, ROCm; model `cstr/whisper-large-v3-turbo-german-ggml`,
`ggml-model-q5_0.bin`, fetched by `eliezer download`): the program takes the 16 kHz mono 16 bit WAV of the service and finds the card
(`ggml_cuda_init: found 1 ROCm devices`). A German sermon of 53 min 48 s (MP3, 48 kHz mono, 42.8 MB) was transcribed through
`POST /v1/audio/transcriptions` in **49 s** (about 66 times real time) in 6 pieces of 10 minutes with a 5 s overlap: 1058 segments,
8133 words, times monotonic, no gap over 25 s, no repeated segments, the joins at 600/1200/1800 s without a lost or doubled sentence,
the Swiss spelling of the speaker kept ("Füsse", "Grösse"). Not measured: the memory of the program, and the word error rate (no
reference text).

**Finding:** with `response_format=verbose_json` the program turns the token times on and then wraps every segment after about 60
characters on a token boundary, which cut words in two ("Füs" / "se."; with `json` the text is whole). The service joins the segments with a
space, so the words reached the text as "Füs se", "bed ienen", "harmon isch". The service therefore sends `split_on_word` from the setting
`backend.whispercpp.split_on_word` (default `true`, per model `extra.split_on_word`; `inference_fields`, tested in
`tests/m8/whispercpp.rs`), so the segments end between words; `max_segment_chars` (default 0) additionally sends `max_len` for a
shorter or longer wrap.

**Token data** (read 2026-12-22 in `examples/server/server.cpp` and `src/whisper.cpp` of the tag v1.9.5, commit
`d1be6fde11ac6e0407606b4e42fe72d34add8037`; `d2a764c` above is the tag object that points to it):

- `segments[].words[]` has one entry **per token**, not per word: `word` (the text of the token with its leading space), `start` and `end`
  (seconds from the start of the audio sent), `t_dtw` (-1 without `--dtw`) and `probability` (`token.p`, 0 to 1). `segments[].tokens`
  holds only the ids. A segment without text tokens has neither key.
- Special and timestamp tokens (id from end-of-text on) are left out by the program.
- `start`, `end` and `t_dtw` are there only with `token_timestamps`, which is on by default for `verbose_json`; the service has to
  send nothing more than before. A time that was not computed is -1 centisecond, so `-0.01`.
- `start` and `end` are an estimate: the program spreads the time of the segment over its tokens by their length. Commit 93f7174
  (branch `fix/segment-timestamps`) measured on two sermons with the bundled program that segments cut at these times start a
  median 0.42 to 0.46 s before their first word. The word times of the answer have the same weakness; `--dtw` (not used here)
  is more exact.
- A character split over several tokens is put together by the program (`utf8_trailing_bytes_needed`), within one segment. Such
  an entry has the `probability` of its **first** token only; the others are lost, so the lowest one can be missed there.
- Bytes that are still not valid UTF-8 (a character cut by a segment border) become U+FFFD in the JSON. With
  `split_on_word=true` the program wraps segments only before a token with a leading space.
- `text` of a segment is made of the same tokens, so the service takes a word with U+FFFD from there (for a program that does
  not put the characters together).

Probe of the installed program (package eliezer 0.6.0, `1.9.5-dev`: the build option `WHISPER_BUILD_IS_DEV` is on by default) on the
CPU with `--no-gpu`, a free loopback port and a generated tone: it loads `models/for-tests-ggml-tiny.bin` of the source tree and
answers `verbose_json`, but that file has no weights, so `segments` was empty. The `probability` field is therefore read from the
source, not seen in an answer of the real program.

What the tests cover instead: `tests/m8/fake_whisper_server.rs` is a stand-in that speaks the interface as described above
(arguments, `/health`, the multipart form, `verbose_json`); `tests/m8/whispercpp.rs` checks the arguments, the environment, the
private directory, the form, error mapping and crashes against it.

## audio.cpp `audiocpp_server`: speech synthesis with voice cloning (read 2026-10-31, commit 18bba55)

The paragraphs below up to "Live check" were written from the source before the program was run; the live check (2026-10-31) follows them and says which statements it confirmed. What was **verified** from the source is the
source of audio.cpp at the pinned commit `18bba55495c8991bbbfe7625234d4d8dbc6e82f4` (fetched over HTTPS and read: `app/server/README.md`,
`app/server/api.md`, `app/server/server_protocol.cpp`, `app/server/runtime.cpp`, `examples/server/README.md`, `docs/tts.md`,
`docs/models/cosyvoice3.md`, `model_specs/chatterbox.json`, `model_specs/cosyvoice3.json`, `src/models/chatterbox/loader.cpp`,
`CMakeLists.txt`, `scripts/build_linux.sh`) and the file lists of the Hugging Face repositories (read with `hf` and the Hub API; nothing
downloaded).

Verified against the source:

- The route is the same as for music: `POST /v1/audio/speech`, JSON. `model` (the entry's `id`), `input` (the text), `language` (a
  top-level string, becomes the language of the text), `speed`/`speaking_rate` (a positive number; an error unless the model's spec
  declares the option, except that 1 is accepted as "not set"), `seed` (and `temperature`, `top_k`, `top_p`, `max_tokens`, ...; also
  inside `options`), `response_format` (`wav` default; `json`/`b64_json` gives base64 WAV in JSON; `mp3` only in a build with the optional
  `mp3_encode` frontend module; `pcm` for streaming), `options` (model specific). `instructions` maps to the model option `instruction`.
- The reference voice for cloning: `voice_ref` is **either a path string or an object** `{"type": "path", "path": ...}` (a path on the
  server's machine; relative paths resolve against the config file's directory) **or** `{"type": "base64", "data": ...}` (WAV bytes,
  also a `data:audio/wav;base64,` URI; decoded limit 5 MiB, so about 110 s of 24 kHz mono 16 bit). `reference_text` is the transcript
  of the reference (a model option; models that do not take it ignore it or refuse it). The service sends `voice_ref` as a `path`
  object built from the file in its own voice directory and never sends `voice`, so the server's own `voice_dir`/`prompt_text` library and
  its `voice_presets` are not used (a name that matches neither is passed to the model as a "cached voice id", which is why the service
  does not send names).
- Response: the WAV file (`audio/wav`, 16 bit PCM from `encode_pcm16_wav`, the sample rate of the model, 24 kHz for Chatterbox as far
  as its S3Gen decoder is concerned; not measured). Errors are JSON with `error.message`; a bad request is 4xx, a failed run 5xx.
- Streaming exists (`stream_format = "sse"` or `"audio"`, base64 PCM chunks) but only for models configured with `"mode": "streaming"`; the
  service does not use it (it joins whole passages, and Chatterbox is `offline` only).
- Model entry of the server config (`models[]`): `id`, `family`, `path` (a `.gguf` **file** for single-file packages such as
  Chatterbox and CosyVoice3, a directory for packages with several files), `task` (`tts`; `clon`/`clone` is the same path for Chatterbox:
  "`tts` is an alias to the same voice-cloning synthesis path"), `mode = "offline"`, `default_request_options` (request options as numbers or
  strings), `session_options` (`chatterbox.weight_type`, `chatterbox.mem_saver`, `chatterbox.multilingual_t3 = v2|v3`,
  `chatterbox.conditionals_cache_slots` default 1, ...; not used by the service, they stay at the program's defaults), `busy_timeout_ms`.
  The service writes `id`, `family`, `path`, `task = "tts"`, `mode = "offline"`, `busy_timeout_ms = 0` and the numbers of `extra.tts_options` as
  `default_request_options`.
- `chatterbox` (docs/tts.md, `model_specs/chatterbox.json`): tasks `tts`, `clon`, `vc`; offline; languages `ar da de el en es fi fr hi it ko
  ms nl no pl pt sv sw tr`; a reference WAV is required ("Built-in voices: not exposed"); the default language is `en`, so the service
  sends the model's `extra.language`. Request options: `exaggeration` 0.5, `guidance_scale` 0.5, `temperature` 0.8, `repetition_penalty`
  1.2, `min_p` 0.05, `top_p` 1, `flow_guidance_scale` 0.7, `max_tokens` 384, `do_sample`, `stop_on_eos`, `text_chunk_size` 128 (the
  program cuts long text itself; the service cuts earlier, at sentence boundaries), `seed`. License of the model: MIT
  (`docs/model_licenses.md`). Speech model with `speed` support: not declared by the spec, so a `speed` other than 1 is expected to be refused.
- `cosyvoice3` (`docs/models/cosyvoice3.md`): tasks `tts`, `clon`; languages `zh en ja ko de es fr it ru yue`; reference WAV required;
  `template_name` default `zero_shot` (voice cloning with prompt audio **and its transcript**: this is what `<name>.txt` is for),
  other templates `cross_lingual`/`instruct` are not used. Options: `text_chunk_size` 600, `max_tokens`, `min_tokens`, `top_k` 25,
  `num_inference_steps` 10, `seed` 1986. License Apache-2.0.
- Build: `scripts/build_linux.sh --model-set custom --models LIST` passes `LIST` to CMake as `AUDIOCPP_MODELS`; CMake accepts commas
  or semicolons, strips blanks, and takes every name as a target or alias of `audiocpp_add_model(...)` (`minimax_music3`,
  `chatterbox`, `cosyvoice3` exist at the commit; an unknown name stops with "Unknown AUDIOCPP_MODELS entry"). A comma separated list
  therefore builds several families into one `audiocpp_server`. `scripts/build-audiocpp.sh` takes the list from `AUDIOCPP_MODELS`
  (default `minimax_music3`) and keeps one cache stamp per list.
- GGUF packages (file lists of `audio-cpp/audio.cpp-gguf` at its revision `874fcb41`, 2026-10-27, license field `other`, per-model
  licenses in `docs/model_licenses.md`): `Chatterbox-GGUF/chatterbox-q8_0.gguf` (2 088 399 204 bytes) and `chatterbox-f16.gguf`
  (3 744 365 922 bytes), `Chatterbox-Turbo-GGUF/chatterbox-turbo-q8_0.gguf` (English only), `CosyVoice3-GGUF/cosyvoice3-q8_0.gguf`
  (2 257 658 336 bytes) and `cosyvoice3-f32.gguf`. Fetch with `eliezer download audio-cpp/audio.cpp-gguf Chatterbox-GGUF/chatterbox-q8_0.gguf`
  (the repository must be on `huggingface.allow`).

**Live check, 2026-10-31** (workstation with a Radeon RX 7900 XTX, gfx1100, ROCm; `AUDIOCPP_MODELS=minimax_music3,chatterbox
scripts/build-audiocpp.sh` gives a 231 MB `audiocpp_server`; model `Chatterbox-GGUF/chatterbox-q8_0.gguf`, 2 088 399 204 bytes, from
`audio-cpp/audio.cpp-gguf`; a test service on a loopback port with `kind = "tts"`, `extra = { family = "chatterbox", language = "de" }`):

- **Confirmed:** `audiocpp_server` accepts the single `.gguf` file as the model path and lists it as `family: chatterbox`, `task: tts`,
  `loaded: true`. A request without a voice fails inside the program with HTTP 500 `Chatterbox prepare requires speaker reference audio`
  (Chatterbox has no default speaker; see `requires_voice`). With a voice (a 26 s mono 24 kHz recording, mean level -24.5 dB, peak -7.1 dB,
  put in the voice library with `eliezer voices add`) it speaks German.
- **Format:** the answer is a WAV of 24 000 Hz, 1 channel, 16 bit (`X-Audio-Sample-Rate: 24000`, `X-Audio-Channels: 1`, `X-Audio-Bits: 16`).
  The level of the output (mean -23.3 dB, peak -7.2 dB) follows the reference.
- **Speed:** two sentences (7.5 s of audio) took 3.9 s with the model loaded; a poem of 5 176 characters in 20 stanzas (5 min 45 s of audio, about
  20 passages) took 94 s, that is 3.7 times faster than real time.
- **Streaming:** with `stream = true` the first bytes arrived after 3.0 s for a text of 1 500 characters (27 s for the whole answer without
  streaming), the response is chunked and carries the headers above; `eliezer speak --out - | ffmpeg -f wav -i - ...` made an MP3 of the poem
  and the first audio reached the converter after 0.9 s while the rest was still being made. (A first try against a service built before the
  streaming commits answered with `content-length` and one body: `stream` is ignored by an older build.)
- **Read back:** the speech recognition of the same service read the synthesized sentence back almost word for word (the spelling of 1799 is kept:
  "Tirannen"); two words came back changed ("Möros" as "Myros", "Häscher" as "Hescher"), which points to the pronunciation of umlauts in
  that model. The owner listened to the reference, to two verses and to the whole poem and found the result good.

**Round trip, 2026-10-31** (text to speech and back; the first 10 minutes of the transcribed German sermon, 1 504 words, spoken in paragraphs of
about six sentences with the voice library of the test service, then recognized again by the speech recognition of the installed package; the word
error rate is a word-level edit distance after lower-casing and removing punctuation):

| Reference voice | Audio | Synthesis | Words read back | Word error rate |
|---|---|---|---|---|
| A: a 26 s cut of a private family recording | 9 min 56 s | 164 s | 1 503 | 0.8 % (12 edits) |
| B: a 28 s cut from the sermon recording itself (the speaker's own voice) | 8 min 46 s | 152 s | 1 516 | 1.9 % (28 edits) |

Both reference voices were used only locally for this test; nothing was published or handed on. What the differences are:

- **A:** 11 spots, all single words ("leiten" as "leiden", "weg" as "weck", "Gefühl" as "defoe"), no insertion.
- **B:** 14 spots. Real mishearings ("gerührt" as "gehört", "auch" as "auf", "runzeln" as "hunzeln"), numbers ("1" as "eins", "25" as
  "20 20"), spelling ("so wie" as "sowie", "Kinder Gottes" as "Kindergottes", "genieße" as "geniesse", which is the spelling of the
  speaker, not an error) and **one insertion of 11 words** ("haben nehmen den bof kommands einem erst und entstehen und her ich"), the only
  conspicuous spot. Its source is most likely the recognition of the read-back (a hallucination on a silent or noisy stretch), not the
  synthesis; it accounts for the 12 extra words. Without it and without the Swiss spelling, B is at about 1 %.
- **Weakest point: digits.** Verse and year numbers ("Epheser 5, 21-33") are read back differently. A step before the synthesis that writes numbers
  as words would help; it is not implemented.
- The synthesis ran 3.6 and 3.5 times faster than the audio. The round trip says that the speech is **understandable** with both voices over ten
  minutes (a stable result, no drift in the text); it does not say how close the voice sounds, which is judged by ear.

Not verified (the live check did not cover these):

- That all passages of one request have the same format (the service refuses to join parts that differ and answers 502; a stream ends with
  an aborted connection), and that dropping the HTTP request to `audiocpp_server` (a client that went away) stops the program's work on that
  passage and frees the GPU. Playback in `sox` and `mpv` (`ffmpeg`, `ffplay` and `pw-play` were used).
- That a changing `seed` or the same `seed` for different passages and voices is accepted: the spec says the cloning settings, including
  `seed`, are "captured during clone preparation; changing it on the same prepared session is rejected". The service sends the same
  `seed` for every passage of a request and nothing otherwise; a request with another seed for the same voice may be refused by the program
  (it would show as a 400). To be tested live.
- Memory: `vram_gb = 4.0` of the example is still an estimate for the q8_0 file of 2.1 GB plus the decoders (not measured). The quality of
  German speech with a cloned voice was judged by ear by the owner for one voice only (good); a comparison with CosyVoice3 and a voice of
  a parent who agreed to it is open.
- **Ming-3.0-TTS and XTTS v2 are not available at the pinned commit.** `audio-cpp/Ming-3.0-TTS-0.5B-GGUF` (MIT, `ming-3.0-tts-0.5b-q8_0.gguf`
  and `-bf16.gguf`) was published on 2026-10-21, two days after the commit (2026-10-19), and there is no model target or spec for it in the
  source; the commit has to be moved before it can be tried. XTTS v2 does not appear anywhere in audio.cpp (no target, no spec, no GGUF
  repository under `audio-cpp`); it is not served by this backend.
- mp3 and flac are not offered: the program writes mp3 only in a build with an optional frontend module, and the service has no encoder
  (symphonia only decodes). `response_format` is `wav`.

What the tests cover instead: `tests/m7/fake_audio_server.rs` answers the request as described above (the model entry, `voice_ref` and
the options are recorded); `tests/m7/audiocpp.rs` checks the configuration file, the request body and the error mapping;
`tests/m9/tts_api.rs` checks the endpoints with the fake backend.

**Live check, 2026-10-31** (real `audiocpp_server` with `chatterbox-q8_0.gguf`): the `.gguf` file is accepted as the model `path`, the
model loads, and `GET /v1/models` reports the family with `task: tts`. **Chatterbox needs a reference voice**: a request without
`voice_ref` fails with HTTP 500 `{"error":{"message":"Chatterbox prepare requires speaker reference audio","type":"server_error"}}`.
The service therefore has `extra.requires_voice` (set for Chatterbox in the example configuration) and answers such a request with a 400
before it reads anything. The message of any error answer of the program is written to the log at WARN (`error.message`, control
characters removed, cut to 300 characters, never the request text). It is not put into the API answer: the error types of the service are
unit values without a detail field, and a program message could leak internals.

## llama.cpp in `llama-cpp-sys-2` 0.1.160: Qwen4 and expert offload (read 2026-12-08)

- `src/llama-arch.cpp` lists `qwen4exp` (`LLM_ARCH_QWEN4EXP`, model in `src/models/qwen4exp.cpp`). Its n-gram table
  `per_layer_token_embd` is an input-layer tensor created with `TENSOR_READ_LAZY` and prefetched from the file, so it is
  not placed on the GPU.
- `--n-cpu-moe N` (`common/arg.cpp`) adds one buffer override per layer `0..N-1` with the pattern
  `blk\.I` + `LLM_FFN_EXPS_REGEX` (`\.ffn_(up|down|gate|gate_up)_(ch|)exps`, `common/common.h`) to the CPU buffer type. The
  crate offers `LlamaModelParams::add_cpu_buft_override(Pin<&mut Self>, &CStr)`; it stores the pointer, so the pattern
  must outlive the params. Its own `add_cpu_moe_override` lacks `gate_up`, so Eliezer builds the patterns itself.
- Qwen3-Coder may omit the opening `<tool_call>`; `common/parsers/qwen3-coder.cpp` accepts `<function=NAME>` for a known
  tool name as the start of a call.
- `llama_cpp_2::send_logs_to_tracing` installs a C log callback. The crate maps `GGML_LOG_LEVEL_NONE` to
  `unreachable!()`, which would abort the process inside the callback; a continuation line (`CONT`) before any other
  line of a module would read that level. No `NONE` or leading `CONT` call site was found in the vendored sources (the
  progress dots follow an INFO line), so the risk is accepted and noted here. Check again with every update of
  llama-cpp-sys-2, and before turning on further backends (`mtmd` for vision, Vulkan), whose log lines were not all
  read. The crate also splits a message ending in a newline at `len - 1`, which an empty message would underflow;
  none was found.
- With embeddings on, llama.cpp marks every input token as an output and warns once per batch if the caller did not
  ("embeddings required but some input tokens were not marked as outputs"); Eliezer marks them itself.

## llama.cpp v1.1.1 through llama-cpp-rs pull request 1207 (read and built 2026-12-09)

- The pull request was merged on 2026-12-09 as commit `8057364` of utilityai/llama-cpp-rs `main`, which the dependency
  points at until 0.1.162 is on crates.io. Its tree is identical to commit `b48b08f` of the pull request's branch, which
  was read and built here (same tree hash `f9c6c7f`).
- llama-cpp-2 / llama-cpp-sys-2 0.1.162 at that commit carry llama.cpp v1.1.1
  (`1579b025`, 4 December). `src/llama-vocab.cpp` maps the pre-tokenizer `qwen4` to `LLAMA_VOCAB_PRE_TYPE_QWEN35` with
  `ignore_merges`. Eliezer's code compiles unchanged against the wrapper.
- The build script forwards every `GGML_*` and `CMAKE_*` environment variable to cmake. A Cargo dev build makes it
  `RelWithDebInfo`, `--release` makes it `Release`.
- ROCm 7.2.0 (AMD clang 22.0.0git, roc-7.2.0 26014) fails on `fattn-mma-f16-instance-f16-f16-ncols1_32-ncols2_1.cu`
  and `…ncols1_64-ncols2_1.cu` for gfx1100: `Illegal instruction detected: Operand has incorrect register class`
  (`V_CMP_NE_U32_e32 0, $src_private_base`), in Release as well. One instance reproduces alone with the flags of
  `ggml-hip`. llama.cpp #32930 (30b90018, "Use the MMA FA kernel for maskless attention on RDNA") removed the
  `ncols2 == 1` guard under `AMD_WMMA_AVAILABLE`; reverting it makes both compile. `GGML_CUDA_FA=OFF` builds; llama.cpp
  then logs "Flash Attention not supported, set to disabled". Reported as llama.cpp issue #34167 (2026-12-09).
- Open: without flash attention llama.cpp computes the attention scores as a full matrix per micro-batch, about
  context × `n_ubatch` × query heads × 4 bytes of compute buffer (estimated about 2 GB at 32k context with 32 heads,
  not measured). The calculated estimate keeps its flat 0.5 GB of buffers, and `arch` does not carry the number of
  query heads; until the buffer is measured on the card, models with a long context should get a measured `vram_gb`.
- llama.cpp logs through the tracing target `llama-cpp-2` once `send_logs_to_tracing` is called; the service keeps WARN
  and above for that target.
- Qwen4's chat template (`models/templates/Qwen4-35B-A3B.jinja` in llama.cpp; the template in the unsloth GGUF failed at the
  same line) uses `{% generation %}` … `{% endgeneration %}` (transformers' assistant mask); llama.cpp's own Jinja parser
  knows it, minijinja 2.24 does not. Reasoning efforts in the template: `xhigh`, `high` (default), `low`, `off`.
