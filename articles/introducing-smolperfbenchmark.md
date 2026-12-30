# smolperfleaderboard: Measuring Small Models Where They Actually Run

**Yuvraj Singh** · 2026  
**Live leaderboard:** [smolperfleaderboard.vercel.app](https://smolperfleaderboard.vercel.app/)  
**Harness:** [github.com/YuvrajSingh-mist/smolperfbenchmark](https://github.com/YuvrajSingh-mist/smolperfbenchmark)

---

![smolperfleaderboard](assets/og-preview.png)

[![smolbenchmark trailer — Measuring Inference Performance of One Weight models on Consumer and Edge](https://img.youtube.com/vi/hCB4Cs9CXLQ/maxresdefault.jpg)](https://www.youtube.com/shorts/hCB4Cs9CXLQ)

Most LLM benchmarks answer a question almost nobody with a Jetson, a Pi, or a phone is asking: *how does this model do on a datacenter GPU with unlimited power and cooling?* That is useful for training research. It is the wrong ruler for the hardware people already own.

**smolperfleaderboard** is a public, reproducible performance leaderboard for small open-weight models on consumer and edge boards. The first live device is the **NVIDIA Jetson Orin Nano Super (8 GB)**. Raspberry Pi 5, OnePlus 10R, Xiaomi Pad 6, and Mac Mini M4 are on the roadmap.

This article is a short research-style introduction to the project: why it exists, how the measurements are defined, what the first Jetson results show, and what you should *not* conclude from them.

---

## 1. The gap

Cloud-facing benches (Arena, HELM-style capability suites, vendor peak-tok/s slides) omit the constraints that dominate on-device deployment:

1. **Power is the budget.** A board capped at 7–25 W does not care about theoretical FLOPs; it cares how many output tokens you get per joule.
2. **Thermals are not optional.** Sustained decode that forces throttling is a different system than a 30-second demo.
3. **The runtime stack matters.** The same GGUF behind `llama.cpp` and behind Ollama can differ enough that a “model ranking” without a backend is incomplete.
4. **Prompt × generation shape matters.** Prefill-heavy and decode-heavy cells tell different stories; a single cherry-picked length hides that.

Existing edge demos often report a single tok/s number under conditions you will never re-run. What was missing was a **shared protocol**: fixed load generator, locked power modes, aligned power/thermal logs, and published artifacts.

That is the gap smolperfleaderboard is built to fill.

---

## 2. What this project is (and is not)

### What it is

A **systems performance benchmark** for small instruct models (roughly 135M–few-B class) on real boards:

- Per-device harness folders (scripts, generators, reports) rather than one opaque mega-framework.
- Public leaderboard with filters for suite, backend, power mode, context, and generation length.
- Headline efficiency metric: **output tokens per joule (tok/J)**, alongside tok/s, TTFT, ITL, power, and junction temperature.

### What it is not

- Not a capability / quality bench (no MMLU, no chat Elo).
- Not a claim that Jetson rankings transfer to phones or Macs.
- Not a vendor scoreboard. Numbers are generated, not hand-authored; caveats ship with the tables.

**Contributions, stated plainly:**

1. A reproducible on-device sweep protocol using pinned **aiperf 0.11.0** (`44addf0`), concurrency 1, fixed prompt×gen cells.
2. A public leaderboard that ranks configs by metrics that matter under power caps.
3. Open artifacts and device READMEs so others can re-run or extend the board list.

---

## 3. Measurement protocol (Jetson, live today)

**Hardware.** Jetson Orin Nano Super 8 GB Developer Kit (Ampere, unified LPDDR5), JetPack R36.x / CUDA 12.x.

**Suites live on the board.**

| Suite | Models (examples) | Prompt × gen sweep |
|---|---|---|
| Non-reasoning | SmolLM2, LFM2.5, Qwen2.5/3, Llama-3.2-1B, Gemma3-1B | `{128,512,1024,2048} × {64,128,256}` |
| Bonsai / Ternary-Bonsai | 1.7B / 4B / 8B class, Q1_0 / Q2_0 | `{256…2048} × {128,256,512}` |

**Backends.** Same local GGUFs served by **llama.cpp (CUDA)** and/or **Ollama**, so backend effects are visible rather than assumed away.

**Stabilization.** Power modes via `nvpmodel` / `jetson_clocks` (7W · 15W · 25W · MAXN). Power and thermals from `tegrastats` (`VDD_CPU_GPU_CV`, junction temps).

**Load generator.** aiperf 0.11.0, typically **20 requests per cell**, concurrency 1. Table cells show **mean ± std** over those requests; chart/sort defaults use aiperf **p50**.

**Jetson tok/J (published definition).** Decode-phase energy:

```text
tok/J = OSL / (decode_power_W × p50_decode_s)
```

Other boards in the repo use related but **not identical** formulas (documented per folder). Do not cross-compare tok/J across devices as if they shared one definition.

---

## 4. Results snapshot (Jetson · non-reasoning · llama.cpp · 25W)

Here is the live site for a representative cell: **context 2048, generation 256**, on Jetson Orin Nano Super at 25W with llama.cpp.

![Figure 1. Live smolperfleaderboard chart view — decode tok/s vs output tok/J.](assets/website-chart.png)

*Figure 1. Chart view on [smolperfleaderboard.vercel.app](https://smolperfleaderboard.vercel.app/) with filters locked to non-reasoning · llama.cpp · 25W · ctx 2048 · gen 256.*

![Figure 2. Live smolperfleaderboard leaderboard table for the same cell.](assets/website-leaderboard.png)

*Figure 2. Leaderboard table for the same filters. Latency/throughput cells show mean ± std over ~20 aiperf requests; sort still uses p50.*

### Finding 1 — Efficiency tracks size hard under a 25W cap

On this cell, **SmolLM2-135M** leads at roughly **165 tok/s** and **~29.6 tok/J**. Moving to ~1B-class instruct models (Llama-3.2-1B, Gemma3-1B) drops both throughput and tok/J by several× on the same board and backend. If your constraint is joules (or sustained heat), parameter count is not a free variable.

### Finding 2 — Rankings are cell- and backend-conditioned

The leaderboard is filterable for a reason. Changing power mode, context, generation length, or switching llama.cpp ↔ Ollama reshuffles relative order. Treat any single screenshot as **one conditioned slice**, not a universal model ranking.

### Finding 3 — The interesting object is the config, not the model name alone

A row is `(device, suite, model, quant, backend, power mode, ctx, gen)`. Publishing only “Model X = N tok/s” throws away the axes people need to reproduce the claim.

---

## 5. How to read the leaderboard without fooling yourself

1. **Pick the device tab first.** Only Jetson is live today; other tabs are placeholders until those runs publish.
2. **Lock the filters** to the cell you care about (power, ctx, gen, backend).
3. **Use tok/J when energy matters; tok/s when latency matters.** They often agree directionally on one board, but not always.
4. **Open the column `i` tips** on the site for the exact statistic behind each column.
5. **Read the device report** for full sweeps, OOMs, and methodology notes ([Tiny LLM / Jetson write-up](https://www.smolhub.com/posts/jetson-nano-super-benchmark-non-reasoning/), [Bonsai write-up](https://www.smolhub.com/posts/jetson-orin-nano-super-bonsai-benchmark/)).

---

## 6. Limitations (please keep these attached)

Honest scope is part of the product:

- **Capability is out of scope.** A faster 135M model is not “better” for your task without a quality evaluation.
- **One live device so far.** Cross-device conclusions wait for Pi / phone / Mac Mini publication.
- **tok/J formulas differ by hardware family** in the harness. Do not merge Jetson decode-phase tok/J with Pi window-average tok/J into one chart.
- **Synthetic prompts.** aiperf fixed-length synthetic loads are for systems measurement, not chat realism.
- **Concurrency 1.** Multi-user serving needs a different study.
- **Quantization is part of the config.** Q4_K_M vs Q8_0 changes both footprint and speed; compare like with like.

If you cite a number from the leaderboard, cite the **full config** and the date you looked.

---

## 7. Reproducing a run

From the harness repo:

```bash
git clone https://github.com/YuvrajSingh-mist/smolperfbenchmark.git
cd smolperfbenchmark
uv sync
.venv/bin/aiperf --version   # must print 0.11.0
```

Jetson non-reasoning (25W sweet spot), from that device folder:

```bash
bash bench-non-reasoning.sh --power-mode 1
```

Useful flags: `--backend llamacpp|ollama|both`, `--only <substring>`, `--reqs N`, `--resume <dir>`, `--dry-run`. Scripts auto-relaunch into `tmux`. Details live in each device README.

---

## 8. Why publish this as a leaderboard

A static blog table goes stale the week after you ship it. A filterable leaderboard makes the **conditioned** nature of edge performance visible: same model, different power mode, different story. The long-form reports still matter for narrative and failure modes; the leaderboard is the index.

The project goal is practical: help someone choose a model that **fits**, **stays cool enough**, and **spends joules honestly** on hardware they can buy.

---

## Citation

If you use smolperfleaderboard — the leaderboard, harness, or results — please credit this work:

```bibtex
@misc{singh2026smolperfleaderboard,
      title={smolperfleaderboard: On-Device LLM Leaderboard},
      author={Yuvraj Singh},
      year={2026},
      howpublished={\url{https://github.com/YuvrajSingh-mist/smolperfbenchmark}},
}
```

**License:** MIT.  
**Contact:** [yuvraj.mist@gmail.com](mailto:yuvraj.mist@gmail.com)

---

### Links

- Leaderboard: https://smolperfleaderboard.vercel.app/
- Harness: https://github.com/YuvrajSingh-mist/smolperfbenchmark
- Jetson non-reasoning report: https://www.smolhub.com/posts/jetson-nano-super-benchmark-non-reasoning/
- Bonsai report: https://www.smolhub.com/posts/jetson-orin-nano-super-bonsai-benchmark/

---

*Figures 1–2 are real screenshots of [smolperfleaderboard.vercel.app](https://smolperfleaderboard.vercel.app/) (Jetson non-reasoning · llama.cpp · 25W · ctx2048 × gen256). Open the site for interactive filters.*
