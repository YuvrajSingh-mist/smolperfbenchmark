<div align="center">

# smolperfleaderboard

**A public on-device LLM benchmark leaderboard for small open-weight models on consumer and edge hardware**

[![license: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) [![dataset: CC BY 4.0](https://img.shields.io/badge/dataset-CC_BY_4.0-lightgrey)](LICENSE-DATASET) [![Sponsor: GitHub](https://img.shields.io/badge/Sponsor-GitHub-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/YuvrajSingh-mist) [![Buy me a coffee](https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=black)](https://ko-fi.com/O7W120DR8R)

</div>

Most LLM benchmarks assume a datacenter GPU with unlimited power and cooling. This one measures what hardware you already own can actually sustain under a locked power cap: **output tokens per joule (tok/J)**, throughput, TTFT, ITL, power, and thermals, with **llama.cpp vs Ollama** compared on the same GGUFs.

- **Live leaderboard:** [smolperfleaderboard.vercel.app](https://smolperfleaderboard.vercel.app/)
- **Results on Hugging Face:** [huggingface.co/YuvrajSingh9886](https://huggingface.co/YuvrajSingh9886)

Each device folder is self-contained with its own benchmark scripts, chart generators, and published reports. Results are generated, never hand-authored. The goal is to map out what actually runs well on the devices people already own.

## Repository Layout

```
smolperfleaderboard/
├── README.md                                # this file
├── LICENSE                                  # Apache-2.0: code, scripts, tooling
├── LICENSE-DATASET                          # CC BY 4.0: results, artifacts, leaderboard data
├── NOTICE
├── CITATION.cff
├── tools/                                   # hf_cards.py: license guard for HF dataset cards
├── pyproject.toml                           # uv: aiperf 0.11.0 + chart libs
├── uv.lock
├── .python-version                          # 3.12
├── leaderboard/                             # github.io redirect stub → Vercel
├── leaderboard-site/                        # private site clone (gitignored; see its README)
│
├── benchmark-jetson-nano-orin-super/         # NVIDIA Jetson Orin Nano Super 8GB
│   └── single-node/                         # single-board benchmarks
│       ├── non-reasoning-models/            # 8 tiny instruct LLMs (135M-1.2B)
│       │   ├── README.md
│       │   ├── bench-non-reasoning-models-v2.sh
│       │   ├── generate_combined_charts.py
│       │   ├── benchmark_report.md
│       │   └── artifacts/
│       ├── bonsai-models/                   # Bonsai / Ternary-Bonsai family
│       │   ├── README.md
│       │   ├── benchmark_all_bonsai.sh
│       │   ├── generate_combined_charts.py
│       │   └── artifacts/
│       └── mixture-of-experts/              # planned: single-board MoE tier
│
├── benchmark-mac-mini-m4/                   # Apple Mac Mini M4, 16GB unified memory
│   ├── README.md
│   ├── non-reasoning-models/                # dense instruct LLMs
│   │   ├── benchmark_non_reasoning.sh
│   │   ├── lib/                             # report generator
│   │   └── artifacts/charts/
│   └── mixture-of-experts/                  # MoE + dense baselines
│       ├── benchmark-moe.sh
│       ├── lib/                             # report and chart generators
│       └── artifacts/charts/
│
├── benchmark-raspberrypi5/                  # Raspberry Pi 5
│   ├── README.md
│   ├── benchmark_all_cpu.sh
│   ├── generate_report.py
│   └── artifacts/charts/
│
├── benchmark-rtx4050-laptop/                # NVIDIA RTX 4050 Laptop 6 GB
│   └── single-node/
│       ├── README.md
│       ├── full-gpu/                        # full GPU scripts, reports, charts
│       └── hybrid/                          # partial offload scripts, reports, charts
│
└── benchmark-mobile/
    └── Android/                             # OnePlus 10R (Dimensity 8100-Max) via ADB
        ├── README.md
        └── benchmark-non-reasoning.sh
```

## Benchmarks

| Benchmark | Hardware | Models | Report |
|-----------|----------|--------|--------|
| [Non-Reasoning LLM Benchmark](./benchmark-jetson-nano-orin-super/single-node/non-reasoning-models/) | Jetson Orin Nano Super 8GB | 8 tiny instruct LLMs (135M-1.2B) | [yuvrajsingh.io](https://yuvrajsingh.io/posts/jetson-nano-super-benchmark-non-reasoning/) · [local report](./benchmark-jetson-nano-orin-super/single-node/non-reasoning-models/benchmark_report.md) |
| [Bonsai / Ternary-Bonsai Benchmark](./benchmark-jetson-nano-orin-super/single-node/bonsai-models/) | Jetson Orin Nano Super 8GB | Bonsai + Ternary-Bonsai (1.7B / 4B / 8B), Q1_0/Q2_0 | [yuvrajsingh.io](https://yuvrajsingh.io/posts/jetson-orin-nano-super-bonsai-benchmark/) · [local report](./benchmark-jetson-nano-orin-super/single-node/bonsai-models/artifacts/benchmark_report.md) |
| [Mac Mini M4 Dense (Non-Reasoning)](./benchmark-mac-mini-m4/non-reasoning-models/) | Mac Mini M4 16GB | dense instruct LLMs (llama.cpp / Ollama / MLX-LM) | [yuvrajsingh.io](https://yuvrajsingh.io/posts/mac-mini-m4-non-reasoning-benchmark/) · [charts](./benchmark-mac-mini-m4/non-reasoning-models/artifacts/charts/) |
| [Mac Mini M4 MoE](./benchmark-mac-mini-m4/mixture-of-experts/) | Mac Mini M4 16GB | MoE + dense baselines (llama.cpp Metal / MLX-LM) | [yuvrajsingh.io](https://yuvrajsingh.io/posts/mac-mini-m4-moe-benchmark/) · [charts](./benchmark-mac-mini-m4/mixture-of-experts/artifacts/charts/) |
| [Raspberry Pi 5 Tiny LLM](./benchmark-raspberrypi5/) | Raspberry Pi 5 | 8 tiny instruct LLMs (llama.cpp / Ollama) | [yuvrajsingh.io](https://yuvrajsingh.io/posts/raspberry-pi-5-tiny-llm-benchmark/) · [charts](./benchmark-raspberrypi5/artifacts/charts/) |
| [RTX 4050 Laptop GPU suite](./benchmark-rtx4050-laptop/single-node/full-gpu/) | RTX 4050 Laptop 6 GB | 13 models — llama.cpp / Ollama / ExLlamaV3 (`--suite gpu`) | [charts](./benchmark-rtx4050-laptop/single-node/full-gpu/artifacts/charts/) |
| [RTX 4050 Laptop Hybrid suite](./benchmark-rtx4050-laptop/single-node/hybrid/) | RTX 4050 Laptop 6 GB + system RAM | 6 oversized models — llama.cpp / Ollama (`--suite hybrid`) | [charts](./benchmark-rtx4050-laptop/single-node/hybrid/artifacts/charts/) |

Live leaderboard: https://smolperfleaderboard.vercel.app/ (edit/setup: private [`smolperfbenchmark-leaderboard`](https://github.com/YuvrajSingh-mist/smolperfbenchmark-leaderboard) README). The older `smolperfbenchmark.vercel.app` and `smolbenchmark.vercel.app` hosts permanently redirect here.

## Load generator

Published numbers used **aiperf 0.11.0** (`44addf0`). Do not `pip install aiperf` from PyPI (yanked stub). The pin lives in `pyproject.toml` / `uv.lock`.

## Clone anywhere

Clone this repo to any directory. Python deps are installed with **uv** into `.venv/` at the clone root. Scripts look there first.

```bash
# uv: https://docs.astral.sh/uv/  (macOS: brew install uv)
git clone https://github.com/YuvrajSingh-mist/smolperfleaderboard.git
cd smolperfleaderboard
uv sync                         # aiperf 0.11.0 + hf + chart libs
uv sync --extra mac             # Mac Mini only: also mlx-lm
.venv/bin/aiperf --version      # must print 0.11.0
```

Override with `SMOL_VENV=/path/to/venv` if you keep the environment somewhere else.

## Host this was tested on

Harness setup (clone, venv, aiperf, Android ADB host) was run on:

- MacBook Air M1 (2020)
- Mac Mini M4 (2025), 16 GB unified memory

Jetson and Raspberry Pi scripts run **on the board**. The Mac Mini folder is both a DUT and a host.


## License

- **Code / harness** (scripts, generators, device folders): [Apache License 2.0](LICENSE). Keep the copyright notice and [`NOTICE`](NOTICE) when you redistribute.
- **Benchmark results, published artifacts, generated charts, and leaderboard data**: [CC BY 4.0](LICENSE-DATASET). Free to use and adapt, including commercially, **with attribution** to Yuvraj Singh (name + link; indicate changes if you modify).

### Hugging Face artifacts

Every dataset published under [`YuvrajSingh9886`](https://huggingface.co/YuvrajSingh9886) from this harness contains results only (aiperf exports, server logs, `tegrastats` logs, generated reports), so its card must declare `license: cc-by-4.0`. Cards are uploaded outside the repo, so verify them before publishing:

```bash
# fail fast if a card has the wrong license or no citation block
python tools/hf_cards.py check artifacts/llamacpp/*/README.md

# fix local cards, or published ones (needs HF_TOKEN)
python tools/hf_cards.py apply artifacts/llamacpp/*/README.md
python tools/hf_cards.py sync-hf YuvrajSingh9886/jetson-non-reasoning-benchmark-25w
```

Academic paper citation is a community norm (use the BibTeX below); CC BY is what legally requires credit when results or artifacts are shared or adapted.

## Citation

Use the [project DOI](https://doi.org/10.5281/zenodo.23196838) for citations across versions. The archived release has version DOI [10.5281/zenodo.23196839](https://doi.org/10.5281/zenodo.23196839).

If you use smolperfleaderboard, the leaderboard, harness, or results, please credit this work and cite it as (also in [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{singh2026smolperfleaderboard,
  title     = {smolperfleaderboard: On-Device LLM Leaderboard},
  author    = {Singh, Yuvraj},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23196838},
  url       = {https://github.com/YuvrajSingh-mist/smolperfleaderboard}
}
```

## Fuel the benches

Perf benchmarking burns wall-clock, watts, and a lot of coffee. If these numbers helped you pick a board or a model, fuel the next run: [GitHub Sponsors](https://github.com/sponsors/YuvrajSingh-mist) · [Ko-fi](https://ko-fi.com/O7W120DR8R).
