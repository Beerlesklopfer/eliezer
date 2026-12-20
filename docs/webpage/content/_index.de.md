---
title: "Eliezer"
---

## Das Problem {#problem}

Ein Heimserver hat meist eine GPU mit 16 oder 24 GB Speicher. Ein Chat-Modell, ein Bildmodell, eine Spracherkennung und eine Sprachausgabe passen nicht alle gleichzeitig hinein, und ein Desktop-Programm mit Fenster taugt wenig als Dienst im Keller.

Eliezer behandelt den GPU-Speicher als Budget. Er weiß, wie viel Speicher jedes Modell braucht, misst, was die Karte wirklich belegt, verdrängt untätige Modelle nach Priorität, stellt Anfragen in eine Warteschlange, die warten müssen, und verschiebt Sprachmodelle auf die CPU, solange ein Bildmodell die GPU nutzt. Er entstand als Ersatz für LM Studio als Modellserver des selbst betriebenen Familien-KI-Systems [MultiGPT](https://github.com/Beerlesklopfer/multi-gpt) und arbeitet mit jedem Client, der diese Schnittstellen spricht – zum Beispiel [ElageR](https://elager.bernau.family/), der Elektronik-Lagerverwaltung, oder Claude Code mit lokalen Modellen.

Der Name stammt von Eliezer, dem Knecht Abrahams, der dessen Haushalt verwaltete und seine Aufträge ausführte.

## Was es bietet {#serves}

| Art | Endpunkt | Kommandozeile |
|---|---|---|
| Chat, Vervollständigung, Embeddings, Bildverstehen | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages` | `eliezer run` |
| Bilder erzeugen und bearbeiten | `/v1/images/generations`, `/v1/images/edits` | – |
| Musik aus Liedtext und Beschreibung | `/v1/audio/speech` mit einem Musikmodell | – |
| Sprachausgabe, Stimmklonen, Streaming | `/v1/audio/speech`, `/v1/audio/voices` | `eliezer speak`, `eliezer voices` |
| Spracherkennung | `/v1/audio/transcriptions` | `eliezer transcribe` |
| Modelle und Speicher | `/v1/models`, `/api/v1/models/…`, `/api/v1/status` | `ls`, `ps`, `load`, `unload`, `status` |
| Modelle von Hugging Face | `/api/v1/hub/…`, `/api/v1/models/download` | `search`, `get`, `download` |

Eliezer spricht die Anthropic Messages API ebenso wie die OpenAI-API, und seine Verwaltungs-API hat die Form von LM Studio 0.4, sodass bestehende Anbindungen weiter funktionieren. Die vollständige Schnittstelle (englisch): [API-Referenz](https://github.com/Beerlesklopfer/eliezer/wiki/API).

## Wie es arbeitet {#how}

- **Ein Zustandsverwalter.** Eine einzige Supervisor-Task ändert den Zustand; die HTTP-Handler schicken ihr Nachrichten. Alle Entscheidungen – was passt, was verdrängt wird, was wartet – sind reine Funktionen ohne Ein- und Ausgabe und werden ohne GPU getestet.
- **Speicherangaben, denen man trauen kann.** Der Bedarf jedes Modells (Gewichte, KV-Cache für den gewählten Kontext und die Parallelität, Bildprojektor) wird aus dem GGUF-Header berechnet; der nach einem Laden gemessene Verbrauch gilt beim nächsten Mal vorrangig.
- **Die passende Engine für jede Art.** Sprachmodelle laufen im Prozess über llama.cpp. [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), [audio.cpp](https://github.com/0xShug0/audio.cpp) und [whisper.cpp](https://github.com/ggml-org/whisper.cpp) laufen als Kindprozesse – ohne Shell gestartet, mit geleerter Umgebung und bei Untätigkeit wieder beendet.
- **GPU-Vorrang.** Solange ein Diffusionsmodell geladen ist oder wartet, weichen Sprachmodelle mit `device = "auto"` auf die CPU aus, statt es zu verdrängen. Spracherkennung, Sprachausgabe und Musik behalten diesen Vorrang nur, solange sie benutzt werden: Zwei Minuten nach ihrem letzten Auftrag geben sie die GPU zurück, damit ein Sprachdialog das Sprachmodell nicht bei jedem Wechsel neu lädt. Ein Sprachmodell auf der CPU zieht mit seiner nächsten Anfrage zurück auf die GPU, sobald dort nichts mehr Vorrang hat.
- **Modelle, größer als die Karte.** Bei Mixture-of-Experts-Modellen hält `cpu_moe_layers` die Experten-Gewichte der ersten Schichten im Arbeitsspeicher und den Rest auf der GPU; so läuft Qwen4 35B-A3B (23,7 GB) auf einer 24-GB-Karte. Der Anteil im Arbeitsspeicher zählt wie alles andere gegen das RAM-Budget.
- **Audio als Datenstrom.** Lange Texte werden abschnittsweise gelesen und als WAV, PCM oder MP3 gestreamt; die Wiedergabe beginnt, bevor der Text fertig ist.

```bash
echo "Guten Morgen" | eliezer say --file - --voice anna | play -t wav -
eliezer speak --file kapitel.txt --voice anna --format mp3 -o kapitel.mp3
eliezer transcribe ~/Audio --recursive --out ~/Texte --language de
```

## Gemessen auf echter Hardware {#measured}

Ein Rechner mit einer AMD Radeon RX 7900 XTX (24 GB, ROCm), geprüft über die Endpunkte des Dienstes selbst. Die Umstände jeder Messung (englisch): [Status-Log](https://github.com/Beerlesklopfer/eliezer/wiki/Status).

| Aufgabe | Modell | Ergebnis |
|---|---|---|
| Sprachmodell laden, antworten, entladen | Mistral | 1,53 s, 0,37 s, 0,03 s |
| Eine gescannte Rechnung lesen (Bildverstehen) | olmOCR 2 7B, Qwen3.8 27B, Gemma 4 26B | alle drei lasen Rechnungsnummer und Summe richtig |
| Derselbe Prompt auf der GPU, auf der CPU, während ein Bild entsteht, und zurück auf der GPU | Mistral 7B Instruct v0.3 Q4_K_M, Kontext 32 768, 200 Tokens; FLUX.2 klein 4B bei 512×512 | GPU etwa 125 Tokens/s; CPU 11 bis 13,5 Tokens/s, etwa ein Zehntel; der Wechsel auf die CPU verzögert das erste Token um 0,9 bis 1,3 s, der Weg zurück um 0,7 bis 1,6 s ([Prüfskript](https://github.com/Beerlesklopfer/eliezer/blob/main/tests/m6/switch-check.py), englisch) |
| Mixture-of-Experts-Modell größer als die Karte, Experten von 8 Schichten im RAM | Qwen4 35B-A3B UD-Q4_K_M | in 5,2 s geladen, etwa 55 Tokens/s, 21,3 GB auf der GPU |
| Ein Bild zeichnen, 20 Schritte | Qwen Image 2.1 Q4_K_M | 13 s bei 512×512, etwa 80 s bei 1024×1024 |
| Ein Lied komponieren | MiniMax Music 3 Q4_0 | 30 s Musik in 2 min 32 s |
| Einen Text mit geklonter Stimme vorlesen | Chatterbox Q8_0 | 5 min 45 s Audio in 94 s, erster Ton nach 0,9 s |
| Eine deutsche Aufnahme transkribieren | Whisper large-v3-turbo | 53 min 48 s in 49 bis 53 s, etwa 60-fache Echtzeit |
| Text → Sprache → Text, 1 504 Wörter | Chatterbox + Whisper | Wortfehlerrate 0,8 % bis 1,9 % |

## Sicher als Dienst {#security}

- **Positivliste.** Geladen wird nur, was in der Konfiguration steht. Modellnamen in Anfragen sind Schlüssel aus dieser Liste, nie Pfade; kein Wert aus einer Anfrage erreicht ungeprüft eine Kommandozeile oder eine Shell.
- **Geheimnisse bleiben geheim.** API-Schlüssel und das Hugging-Face-Token liegen in Dateien mit Modus 0600 oder in der Umgebung – nie in Logs, Fehlermeldungen oder in Prozessargumenten, die `ps` zeigt.
- **Kontrollierte Downloads.** Nur aus erlaubten Repositories, auf einen Commit festgelegt und gegen SHA-256 geprüft. Abgebrochene Downloads werden fortgesetzt.
- **Klare Ablehnungen.** Jedes Laden wird gegen ein Speicherbudget geplant. Ein Modell, das auch nach dem Verdrängen untätiger Modelle nicht passt, wird mit `409 insufficient_memory` abgelehnt; die Meldung nennt den benötigten und den freien Speicher (auf der CPU auch die Einstellung, die zu erhöhen ist: `[cpu] ram_budget_gb`); ein angeheftetes Modell, das ein Bildmodell von der GPU fernhält, nennt `409 blocked_by_pinned_model`. Eine Anfrage, die länger als `queue_wait_secs` (120 s) wartet, bekommt `503` (`529` über die Anthropic-Schnittstelle). Scheitert ein Backend beim Laden, bekommt die Anfrage `502 backend_error`; das Modell wird 30 s lang nicht erneut geladen, die nächste Anfrage danach versucht es wieder. Das Budget wird geplant, nicht vom Kernel erzwungen: Eine falsche Größe kann Karte oder Arbeitsspeicher trotzdem überbuchen; deshalb hat eine auf der Karte gemessene Größe Vorrang vor der berechneten.
- **Kein stilles Hängen.** Eine Anfrage, bei der das Modell 15 Minuten (einstellbar) keinen Fortschritt macht, endet mit 504 `stalled`, statt den Client endlos warten zu lassen; lange Prompts und Anfragen, die hinter laufenden warten, gelten nicht als hängend.
- **Tests ohne Hardware.** Mehr als 400 Tests laufen ohne Netz und ohne GPU, gegen Stellvertreter-Backends, die die echten nachahmen – samt ihrer Fehler.

## Ausprobieren {#try}

Eliezer gibt es als Debian-Pakete aus einem signierten APT-Repository, ein Paket je GPU-Schnittstelle: `eliezer-rocm` (AMD, mit mitgelieferter ROCm-Laufzeit und den Hilfsprogrammen für Bilder, Musik und Sprache), `eliezer-cuda` (NVIDIA), `eliezer-vulkan` und `eliezer-cpu`. Jedes Release auf GitHub enthält das Repository; `apt upgrade` holt das nächste.

```bash
sudo install -d /usr/share/keyrings
curl -fsSL https://eliezer.bernau.family/apt/eliezer-archive-keyring.gpg \
  | sudo tee /usr/share/keyrings/eliezer-archive-keyring.gpg >/dev/null
echo "deb [signed-by=/usr/share/keyrings/eliezer-archive-keyring.gpg] https://github.com/Beerlesklopfer/eliezer/releases/latest/download ./" \
  | sudo tee /etc/apt/sources.list.d/eliezer.list
sudo apt update
sudo apt install eliezer-rocm      # oder eliezer-cuda, eliezer-vulkan, eliezer-cpu
```

Oder selbst bauen: `scripts/build-deb.sh [rocm|cuda|vulkan|cpu]` in einem Klon des Repositorys. Ein Container-Image mit Compose-Dateien für Docker und Podman gibt es ebenfalls, es enthält aber noch keine Modell-Laufzeit.

Erste Schritte:

```bash
sudo eliezer --config /etc/eliezer/config.toml --import ~/.lmstudio/models --dry-run
sudo eliezer --new-key --name multigpt --save
eliezer search "qwen3 coder" --task llm --details
eliezer load qwen/qwen3-coder-30b --context 32768 --parallel 2
eliezer run qwen/qwen3-coder-30b "Erkläre Mutexe in zwei Sätzen" --stats
eliezer ps
```

Voraussetzungen, der systemd-Dienst, Container, GPU-Zugriff und Schlüssel (englisch): [Installationsanleitung](https://github.com/Beerlesklopfer/eliezer/blob/main/INSTALL.MD).

## Stand und Mithilfe {#status}

Version 0.6.0, entwickelt seit Oktober 2026. Alles in den Tabellen oben ist umgesetzt und wurde live geprüft – auf einer AMD-Karte. Auf NVIDIA hat ein Tester Eliezer auf einer RTX 5060 Ti (16 GB, CUDA 13.2) gebaut, und die Live-Prüfung mit einem Sprachmodell lief samt NVML-Messung durch ([Bericht](https://github.com/Beerlesklopfer/eliezer/issues/18), englisch); Bildmodelle, Sprachausgabe, Spracherkennung und Musikmodelle liefen auf NVIDIA noch nicht.

**Wenn Sie eine NVIDIA-Karte oder eine andere AMD-Generation haben oder den Vulkan- oder CPU-Build ausprobieren möchten:** Ein halbstündiger Test und wie Sie das Ergebnis melden, steht (englisch) in [TESTING.md](https://github.com/Beerlesklopfer/eliezer/blob/main/TESTING.md).

Kein Ziel sind Cluster, Benutzerverwaltung, Abrechnung oder eine Weboberfläche. Rechte und Abrechnung gehören zum Client; Eliezer führt aus und meldet Fakten.
