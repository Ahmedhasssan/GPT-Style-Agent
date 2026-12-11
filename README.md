# GPT-Style-Agent: a private ChatGPT-style AI on your own Mac

A ChatGPT-like chat experience that runs entirely on a Mac. No cloud and no subscription,
and your chats never leave the machine.

- **Open WebUI** gives a ChatGPT-style chat interface (runs in Docker).
- **Ollama** runs the language models natively, so they use the Apple GPU (Metal).
- **MLX models** can be served next to them through an OpenAI-compatible API.
- **[FreeToken-Metal](https://github.com/FlashML-org/FreeToken-metal)** serves large mixture-of-experts models that would not fit in memory, by streaming experts from the SSD.
- **A model picker** downloads the models that fit your Mac's memory.
- **A benchmark** tests each model on agent tool use, reasoning, coding and instruction
  following, then ranks them in a leaderboard.

Status: work in progress, improved regularly.

## Hardware

Built and tested on:

| | |
|---|---|
| Computer | Mac Studio |
| Chip | Apple M5 Max |
| CPU | 18 cores (6 Super + 12 Performance) |
| GPU | 40 cores (Metal) |
| Memory | 48 GB unified memory |
| OS | macOS 27 |

All AI models run locally on this machine. A Mac with less memory works with smaller models.

### Choosing hardware for forward deployment

This setup doubles as a blueprint for AI deployed on-site (offline, private, no per-token cost).
When sizing hardware for a deployment, match:

- **Memory to the models:** the model, its context (KV cache) and headroom must fit; with FreeToken's
  SSD offload, large MoE models still run, at lower speed.
- **Speed to the users:** tokens per second per user, and how many users at once.
- **The site:** power, space, noise and whether it must run without internet.
- **Cost:** a one-time hardware cost instead of monthly per-token cloud bills.

### Large models with FreeToken-Metal

Open WebUI can also use FreeToken-Metal through an OpenAI-compatible endpoint (for example via
[llama-swap](https://github.com/mostlygeek/llama-swap), which starts the right model on demand).
On the hardware above, a 35B mixture-of-experts model (4-bit) runs at about 166 tokens/s.

## Requirements

- A Mac with Apple Silicon
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) and [Ollama](https://ollama.com)
- [uv](https://docs.astral.sh/uv/) for the Python scripts
- For MLX models: a Python environment with `mlx-lm` installed (set `VENV` in `mlx_server.sh`)

## Usage

```bash
./webui.sh start              # start Open WebUI and open http://localhost:3000
./webui.sh status             # what is running, and which models the UI can see
./webui.sh update             # newest Open WebUI version (chats and settings are kept)

./mlx_server.sh start         # optional: serve MLX models on port 8081

uv run ollama_models.py       # plan which models fit this Mac
uv run ollama_models.py --pull

uv run bench/run.py --quick   # test the models
uv run bench/run.py --report  # leaderboard only
```

Benchmark results: [bench/results/leaderboard.md](bench/results/leaderboard.md)
