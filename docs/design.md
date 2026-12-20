# Design

## 1. Goals and non-goals

**Goals**
- A student VLM that describes NVR events with measured accuracy close to a
  32B teacher, running on Jetson beside Frigate without destabilizing it.
- Every claim backed by a committed, reproducible number.

**Non-goals**
- A general-purpose VLM. The student is specialized for one task.
- Replacing the detector. YOLOv9 stays the trigger; the VLM only describes.
- Cloud inference. Everything runs on the LAN.

## 2. Deployment architecture

Two deployment targets, chosen by memory, not compute.

```mermaid
flowchart TB
    subgraph Nano["Orin Nano Super, 8 GB (NVR host)"]
        F["Frigate<br/>~3.8 GB resident"] --> D["YOLOv9-s, ONNX Runtime + TensorRT EP"]
        S2["Option B: 2B student, llama.cpp<br/>(only if it fits the ~3 GB left)"]
    end
    subgraph NX["Orin NX 16 GB (dedicated VLM host)"]
        S4["Option A: 4B student, vLLM (W4A16)<br/>OpenAI-compatible API"]
        LC["Baseline: same student, llama.cpp (GGUF)"]
    end
    F -- "GenAI request:<br/>snapshot + prompt" --> S4
    F -. "or local" .-> S2
    F -- "MQTT event + description" --> HA["Home Assistant"]
```

**Option A (primary): split nodes.** Frigate stays on the Nano; the student runs
on the 16 GB NX. Neither workload can starve the other, and the NX has room for
the 4B student at FP16 (~8 GB of weights, the accuracy reference) as well as the
4-bit build that is actually deployed.

### Serving runtime

The student is served with **vLLM**, NVIDIA's documented LLM/VLM serving path
on Jetson Orin, with 4-bit weight-only quantization (W4A16) as NVIDIA recommends
for Orin NX. The **same student under llama.cpp** (GGUF) is the baseline:
llama.cpp is the community default on edge devices and the likely runtime for
the 2B on the Nano. Both expose the OpenAI-compatible API, so the labeler,
evaluation and Frigate's GenAI integration use one client
(`vlm-distill-label --api openai`).

TensorRT Edge-LLM is out of scope: it officially targets Jetson Thor, its Orin
support is experimental, and engine export needs an x86 NVIDIA GPU or a Thor.

**Option B (stretch): co-resident 2B on the Nano.** Measured on the live Nano:
~3.0 GB `MemAvailable` with Frigate running, of which the detector process holds
~2 GB. A 2B student at 4-bit plus a capped image size should fit, but with thin
margin, so the serving path keeps a memory guard (skip the caption rather than
risk a lock-up).

### Memory budget (estimates, to be replaced by measurements)

| Component | Stock 3B via Ollama | Squeezed 3B via llama.cpp | 2B student |
|---|---|---|---|
| Language model weights | ~1.9 GB (Q4) | ~1.5 GB (Q3) | ~1.1 GB (Q4) |
| Vision encoder | ~1.3 GB (F16) | ~0.7 GB (Q8) | ~0.5 GB (Q8) |
| CUDA context + buffers | ~0.5 GB+ | ~0.4 GB | ~0.4 GB |
| Image tokens / KV | uncapped dynamic resolution | ≤448 px, ctx 1024 | ≤448 px, ctx 1024 |
| **Peak** | **~4 GB+ (did not fit)** | **~2.6–3.0 GB** | **~2.0–2.3 GB** |

## 3. Data and labeling pipeline

```mermaid
flowchart LR
    E["Frigate event snapshots<br/>(300–500, stratified)"] --> T["Teacher<br/>Qwen3-VL-32B"]
    T --> J{"Checker agrees?<br/>(Gemma, different family)"}
    J -- "yes" --> TR["Train set"]
    J -- "no" --> HR["Human review"]
    HR --> TR
    E -- "50 held-out frames" --> HT["Human-written labels"] --> TE["Test set"]
```

- **Different-family checker** so the two models don't share blind spots.
- **Human-verified test set** so accuracy measures truth, not agreement with
  the teacher.
- All of this stays local (`data/`, `labels/` are gitignored).

### Caption schema

Structured output makes accuracy measurable per field instead of by fuzzy text
similarity. The canonical definition, including normalization and validation,
is [`src/vlm_distill/schema.py`](../src/vlm_distill/schema.py):

```json
{
  "object": "person | car | dog | cat | other",
  "count": 1,
  "action": "approaching | leaving | delivering_package | picking_up_package | walking_past | standing | parking | parked | driving_past | other",
  "location": "driveway | porch | patio | yard | side_yard | street | sidewalk | garage | other",
  "resident": true,
  "carrier": "amazon | ups | fedex | usps | other | none",
  "unusual": false,
  "summary": "One sentence suitable for a push notification (max 200 chars)."
}
```

### Household-specific fields: context distillation

`resident` and `carrier` are what make a fine-tuned student worth having: a
general model can say "a red pickup pulls in" but cannot know it is *this
household's* car. The teacher gets a short household description in its prompt
(a local, gitignored file); the student is trained on the same images and event
context **without** that description, so it must learn the household from the
pixels. This is context distillation: knowledge that lived in the teacher's
prompt ends up in the student's weights.

### Event context

A snapshot can't tell arriving from leaving. Frigate tracks each object's
normalized path, so every prompt (teacher and student, at training and at
deployment) carries the camera, detector label, event duration and a
plain-language motion description such as "moved from the top to the bottom of
the frame (toward the camera)". See [`context.py`](../src/vlm_distill/context.py).

Scoring ([`metrics.py`](../src/vlm_distill/metrics.py)): exact match on
`object`, `count`, `action`, `location`, `resident`, `carrier`, `unusual`. An unparseable or
out-of-vocabulary answer counts as wrong on every field, so refusing hard
frames can't inflate accuracy; parse rate is reported separately.

## 4. Training

- **Method:** sequence-level knowledge distillation (train on teacher-derived,
  verified captions) with LoRA adapters on the student's language model.
- **Students:** Qwen3-VL-4B (NX) and Qwen3-VL-2B (Nano).
- **Hardware:** Apple M3 Max, 128 GB unified memory (PyTorch MPS or mlx-vlm).
- **Hold-outs:** the 50-frame test set is never seen in training or prompt tuning.

## 5. Evaluation

| Metric | How |
|---|---|
| Field accuracy | Exact match per schema field vs human labels; reported per field and overall |
| Summary quality | Human pairwise preference, student vs teacher, on the test set |
| Quantization loss | Same eval on the merged F16 model vs the deployed quantized model |
| Latency | Snapshot-in to description-out, median and p95, on device |
| Peak memory / CMA | tegrastats timeline joined to request timestamps |
| Power | tegrastats VDD_IN during sustained load |
| Co-tenancy | Frigate detector FPS and skipped frames with vs without the VLM |

## 6. Open questions

- [ ] Qwen3-VL license terms for publishing a fine-tuned adapter (expected
      Apache 2.0; confirm).
- [ ] vLLM build for the NX's JetPack (community reports needed JetPack 6.2.2+
      on Orin) and its Qwen3-VL support.
- [ ] W4A16 quantization path for the LoRA-merged student, and how much
      accuracy it costs (scored against the FP16 student).
- [ ] llama.cpp baseline: GGUF + vision projector for the merged student.
- [ ] How Frigate's GenAI integration reaches vLLM (OpenAI-compatible provider
      with a custom base URL).
- [x] Orin NX memory variant: 16 GB. Cooling: fan on order.
