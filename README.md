# AI Checkpoint LoRA Merger

> ✅ Generic checkpoint + LoRA merger. Works with any safetensors / ckpt / gguf
> diffusion checkpoint and the common LoRA formats found on CivitAI / TensorArt:
> standard linear LoRA (Kohya & Diffusers/PEFT), conv2d LoRA, LyCORIS LoKr,
> LyCORIS LoHa, and DoRA (magnitude). Key matching is fuzzy + architecture
> aware, so it handles Krea 2, Z-Image Turbo, Flux 1 & 2, SD 1.5 / SDXL
> (incl. Illustrious derivatives), SD3, Hunyuan — as long as the LoRA keys
> mirror the base module path. If a specific checkpoint/LoRA combination
> misbehaves, open an issue with a `check_keys_full.py` dump of both files.


A standalone, offline Gradio app that permanently merges one or more LoRA
files into a base diffusion model checkpoint.

No internet access is required to run it — everything happens locally on
your machine.

## Requirements

- Windows, with Python 3.10 or 3.11 installed and on PATH
  (https://www.python.org/downloads/ — check "Add python.exe to PATH")
- Your base checkpoint and LoRA file(s) already downloaded locally

## Install

Double-click `install.bat` (or run it from a terminal). It will:

1. Create a local virtual environment in `.venv`
2. Install Gradio, PyTorch (CPU version), safetensors, gguf

If you have an NVIDIA GPU and want faster merging, after `install.bat`
finishes, run:

```
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

(swap `cu121` for the CUDA build matching your GPU driver — see
https://pytorch.org/get-started/locally/)

## Run

Double-click `run.bat`. This opens the app in your browser at
`http://127.0.0.1:7860`.

## Using the app

1. **Load files** — upload your base model (`.safetensors`, `.ckpt`, `.pt`,
   `.pth`, or `.gguf`) and one or more LoRA files (`.safetensors`, `.pt`,
   `.pth`).
2. **LoRA weights** — a weight slider appears for each LoRA you loaded.
   `1.0` applies the LoRA at its trained strength; lower values apply it
   more subtly, negative values invert its effect.
3. **Settings**:
   - **Compute precision** — precision used for the merge math itself.
     `fp32` is safest/most accurate; `fp16`/`bf16` are faster and use less
     RAM but can lose a little precision.
   - **Output precision** — precision of the saved file. `keep original`
     preserves whatever precision the base checkpoint was in.
   - **Device** — `cpu` works everywhere; `cuda` is faster if you have a
     working GPU build of PyTorch installed.
   - **Output folder / filename** — where the merged `.safetensors` file
     is written. Output is always safetensors, even for ckpt/gguf input.
4. **Check compatibility (dry run)** — before merging, run this to see how
   many LoRA layers actually match your base model's weight names. LoRAs
   trained for a different architecture, or exported in an unexpected
   format, will show up here as "unmatched" rather than silently failing.
5. **Merge & Save** — performs the actual merge and writes the output file.
   The log shows how many layers were merged, skipped, or mismatched.

## Supported LoRA formats

| Format | Key suffixes | Merge math |
|--------|--------------|------------|
| Linear LoRA (Kohya/ComfyUI) | `lora_down.weight` / `lora_up.weight` (+ `.alpha`) | `up @ down * (alpha/rank)` |
| Linear LoRA (Diffusers/PEFT) | `lora_A.weight` / `lora_B.weight` (+ `.default`) | `up @ down * (alpha/rank)` |
| Conv2d LoRA | same suffixes, 4D tensors | flattened matmul, reshaped |
| LyCORIS LoKr | `lokr_w1` / `lokr_w2` (also `lokr_*_a/_b` factorized) | `kron(w1, w2)` |
| LyCORIS LoHa | `hada_w1_a/b`, `hada_w2_a/b` | Hadamard products |
| DoRA | `lora_magnitude_vector` (Kohya) or `dora_scale` (Diffusers) | magnitude-normalized |

Alpha fallback: if a LoRA has no `.alpha` tensor, the `lora_alpha` /
`ss_network_alpha` metadata value is used when present.

## Supported checkpoint containers

- `.safetensors` (incl. fp8-scaled checkpoints with `.weight_scale` — the
  scale convention is auto-detected; `.comfy_quant` tensors pass through)
- `.ckpt` / `.pt` / `.pth` / `.bin` (legacy pickle — beware: these can
  execute arbitrary code, only open trusted files)
- `.gguf` (fp16 / fp32 / bf16 / block-quantized via gguf dequantize)

## Streaming merge

For large checkpoints (10 GB+), the merger uses a streaming approach: reads
the base tensor-by-tensor and writes the output incrementally, so peak RAM
stays ~ one tensor plus the small LoRA files. This lets a 31 GB checkpoint
merge on a machine with only 4–5 GB free RAM. Output is always safetensors.

## Fused QKV support

Some architectures (e.g. Z-Image Turbo) store Q/K/V as one fused
`attention.qkv.weight` while LoRAs target separate `to_q` / `to_k` / `to_v`.
The merger detects this and applies each LoRA to its own contiguous slice
(order `[q; k; v]`), then recombines. `attention.to_out.0` keys are mapped
to native `attention.out` automatically.

## How it works

LoRA weight files store, for a subset of layers, a low-rank pair of
matrices plus an optional `alpha` scaling value. Merging bakes each LoRA in
by computing, for every matched layer:

```
new_weight = base_weight + delta(LoRA) * your_weight_slider
```

This is applied directly to the base checkpoint's tensors and the result
is saved as a new, standalone `.safetensors` file — no LoRA loader needed
at inference time.

Key matching runs three strategies in order:
1. exact key match,
2. architecture-specific diffusers→native translation (verified Krea 2
   table; other architectures rarely need it),
3. fuzzy match via prefix/suffix-stripped normalized keys.

Any layer it can't confidently match is reported, not guessed.

## Notes / limitations

- Loading puts the full base model in memory (RAM, or VRAM if using
  `cuda`). Make sure you have enough — check your checkpoint's file size
  as a rough guide.
- Conv LoHa with `hada_t1`/`hada_t2` and 4D LoHa tensors are not merged
  yet (reported as shape mismatch, not silently skipped).
- GGUF input is dequantized and saved back as safetensors; GGUF output is
  not supported yet.
- Always run "Check compatibility" first on a new LoRA/base combination
  before trusting the merged output.

---

## Roadmap

This project is under active development.

Planned additions include more advanced merge algorithms, additional checkpoint
utilities, model inspection tools, and workflow features aimed at making model
engineering accessible without requiring ComfyUI.
