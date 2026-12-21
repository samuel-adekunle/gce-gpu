# gce-gpu

Single static Go 1.26 binary consolidating GCE GPU lifecycle CLIs and remote runtime services with zero external Go dependencies and `//go:embed` shell/systemd templates:

- **`vllm-lab`**: manages the GCE L4 + vLLM learning lab VM (`gpu-lab`), Tailscale ACL/reverse-path verification, snapshot sleep/wake, Prometheus metrics summaries, `vllm bench serve`, and quota checks.
- **`vllm-idle-watch`**: oneshot idle/unreachable poweroff watchdog uploaded to `/usr/local/bin/vllm-idle-watch` on `gpu-lab`.
- **`whisper-gpu`**: manages the ephemeral GCE L4/T4 `ghcr.io/ggml-org/whisper.cpp:main-cuda` server (`whisper-l4`), IAP SSH tunnel (`whisper-gpu-tunnel.service`), and Storyteller API v2 transcription settings switching.
- **`whisper-serve`**: OpenAI-compatible HTTP adapter (`GET /health`, `POST /v1/audio/transcriptions`) uploaded to `/tmp/whisper-app/whisper-serve`, normalizing `whisper-server` output into Storyteller's `verbose_json` schema.

## Build

```bash
CGO_ENABLED=0 go build -trimpath -o bin/gce-gpu ./cmd/gce-gpu
```

## Usage

Invoke directly via subcommand:

```bash
gce-gpu vllm help
gce-gpu whisper help
gce-gpu idle-watch --help
gce-gpu whisper-serve --help
```

Or symlink `vllm-lab`, `whisper-gpu`, `vllm-idle-watch`, and `whisper-serve` to `gce-gpu`; dispatch follows `filepath.Base(os.Args[0])`:

```bash
vllm-lab status
whisper-gpu up --spot
whisper-gpu down
```

## Security Model

- Secrets (`VLLM_API_KEY`, `HF_TOKEN`, Tailscale auth key, `WHISPER_API_KEY`) never enter GCE metadata or CLI argv; they are piped over IAP SSH stdin into `0600` files on the VM.
- `whisper-serve` enforces constant-time Bearer `WHISPER_API_KEY` verification, a 60s stalled-upload idle timeout (expiring the read deadline and sending `Connection: close` on abort), a 1 GiB upload cap, duplicate `file`-part rejection, and a concurrency cap of 2 in-flight upstream requests.
- Local state files (`state.env`, `whisper-gpu.env`) and generated API keys are written atomically with mode `0600` inside `0700` directories; `whisper-gpu down` verifies zero remaining VMs and disks and surfaces all `gcloud` errors before removing state.
- On `create`, `up`, and `wake`, `vllm-lab` verifies that the VM joins the tailnet with `tag:gpu-lab` and is online, then fails closed unless the VM's reverse-path probe returns `BLOCKED` (`create` installs `iputils-ping` and aborts before starting vLLM; `up` and `wake` run the isolation check before waiting for health and stop `vllm.service` if isolation fails). The reverse-path probe checks ICMP (`ping`), so confirm separately that your Tailnet ACL grants `tag:gpu-lab` zero outbound TCP grants.

## Prerequisites

- Enabled GCP APIs: Compute Engine (`compute.googleapis.com`) and Cloud IAP (`iap.googleapis.com`).
- VPC firewall rule allowing TCP `22` from Google IAP (`35.235.240.0/20`) to instances tagged `vllm-lab` (often named `allow-ssh-iap`).
- Tailscale ACL policy assigning `tag:gpu-lab` with zero outbound grants and allowing inbound access only from your client tag (for example `tag:server`).

## Configuration

GCP project resolution follows `PROJECT_ID` -> `GCP_PROJECT` -> `gcloud config get-value project --quiet`. The `gcloud` executable is resolved via `GCLOUD` -> `$PATH` -> `~/.local/bin/gcloud`.

## Test

```bash
go vet ./...
go test -race -v ./...
```
