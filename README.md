# jetson-nvr-vlm-distill

[![CI](https://github.com/felixgalindo/jetson-nvr-vlm-distill/actions/workflows/ci.yml/badge.svg)](https://github.com/felixgalindo/jetson-nvr-vlm-distill/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)

Distilling a 32B vision-language model into a 2B–4B student that describes
security-camera events on NVIDIA Jetson, next to a running NVR.

> **Status: in progress.** Design and plan are below; results tables will be
> filled in as each stage lands. Numbers in this repo are measured, not quoted.

## The problem

A Jetson Orin Nano (8 GB shared CPU/GPU memory) already runs
[Frigate NVR with YOLOv9 on TensorRT](https://github.com/felixgalindo/frigate-jetson-orin-nano).
Detection says *"person"*; it doesn't say *"person leaving a package at the
door."* Vision-language models can, but:

- Off-the-shelf small VLMs caption security footage poorly.
- Good VLMs are 30B+ and don't fit on a Jetson.
- On the Nano, Frigate already uses ~3.8 GB. Running a stock 3B VLM beside it
  hard-locked the board (GPU memory on Jetson cannot be swapped out).

## The approach

Use a large **teacher** on a workstation to label real event frames, cross-check
the labels with a model from a different family, have a human verify the
disagreements and the test set, then LoRA-fine-tune a small **student** that
fits on the edge device.

```mermaid
flowchart LR
    subgraph Edge["Edge (home LAN)"]
        CAM["IP cameras"] --> NVR["Jetson Orin Nano<br/>Frigate + YOLOv9 (TensorRT)"]
        NVR -- "event snapshot" --> VLM["Jetson Orin NX<br/>distilled student VLM<br/>(vLLM, 16 GB)"]
        VLM -- "description" --> NVR
        NVR -- "MQTT" --> HA["Home Assistant<br/>notifications"]
    end
    subgraph WS["Workstation (Apple M3 Max, 128 GB)"]
        T["Teacher: Qwen3-VL-32B"] --> C["Checker: Gemma (different family)"]
        C --> H["Human review:<br/>disagreements + test set"]
        H --> L["LoRA fine-tune student"]
        L --> Q["Merge + quantize"]
    end
    NVR -. "exported frames (never leave the LAN)" .-> T
    Q -. "quantized student" .-> VLM
```

Detection alerts never wait on the VLM: the plain alert fires on schedule and the
description enriches it when it arrives.

## Plan

| # | Stage | Runs on | Output |
|---|---|---|---|
| 0 | Export event frames (day/night, person/car/animal, near/far) | Orin Nano | Private dataset |
| 1 | Teacher captions → checker verifies → human reviews disagreements + 50-frame test set | Workstation | Train/test labels |
| 2 | Baseline: score stock students and the teacher on the test set | Workstation | "Before" accuracy |
| 3 | LoRA fine-tune Qwen3-VL-4B and -2B students | Workstation | Adapters, training curves |
| 4 | Merge, quantize, re-score (quantization must not erase the gain) | Workstation | "After" accuracy |
| 5 | Deploy: vLLM (W4A16) on the Orin NX vs llama.cpp baseline, benchmarked beside live Frigate | Orin NX / Nano | Latency, peak memory, power |
| 6 | Wire into Frigate GenAI + notifications; write-up | Edge | Article, model card |

See [docs/design.md](docs/design.md) for the detailed design, memory budget and
evaluation method.

## Privacy

This project trains on footage from a private home. **No camera frames,
captions or labels are ever committed or published**: they describe people and
routines, not just pixels. The repo contains code, configs, prompts and
aggregate results only. Examples in the docs use public-dataset images.

## Results

*To be filled in per stage.*

| Model | Field accuracy (test set) | Latency / event | Peak memory | Device |
|---|---|---|---|---|
| Teacher (Qwen3-VL-32B) | — | — | — | Workstation |
| Student 4B, stock | — | — | — | — |
| Student 4B, distilled | — | — | — | Orin NX |
| Student 2B, stock | — | — | — | — |
| Student 2B, distilled | — | — | — | Orin Nano |

## Development

```bash
make setup      # .venv, dev tooling, pre-commit hooks
make check      # lint, strict typing, tests with coverage, privacy guard
```

Labeling and review run on the workstation; outputs land in gitignored `labels/` and `data/`:

```bash
vlm-distill-label --model qwen3-vl:32b-instruct --household prompts/household.local.md \
    --out labels/teacher.jsonl
vlm-distill-review labels/teacher.jsonl --compare labels/checker.jsonl   # -> data/review-teacher.html
```

| Path | Contents |
|---|---|
| `src/vlm_distill/schema.py` | Caption schema: parsing raw model output, normalization, validation |
| `src/vlm_distill/metrics.py` | Field-level accuracy against human labels |
| `src/vlm_distill/sampling.py` | Stratified event sampler (label × day/night × camera, near-duplicate gap) |
| `src/vlm_distill/context.py` | Event context for prompts: camera, detector label, duration, motion from the track |
| `src/vlm_distill/label.py` | Labeler: Ollama or any OpenAI-compatible server (vLLM, llama.cpp), schema-constrained output, resumable JSONL |
| `src/vlm_distill/events.py` | Rules mapping a caption to the notification category a homeowner sees |
| `src/vlm_distill/review.py` | Local review page: frame beside caption, model disagreements highlighted, edits exported as JSONL |
| `src/vlm_distill/privacy.py` | Guard that blocks frames, captions and site details from git (pre-commit + CI) |
| `tests/` | pytest suite, ≥90% branch coverage enforced |
| `docs/design.md` | Architecture, memory budget, labeling and evaluation design |

## License

[Apache 2.0](LICENSE). Model weights carry their upstream licenses.

## Related

- [frigate-jetson-orin-nano](https://github.com/felixgalindo/frigate-jetson-orin-nano):
  the NVR this plugs into (roadmap item: local VLM event descriptions).
