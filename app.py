"""
Rekty AI Tools Checkpoint LoRA Merger
-------------------------------------
Standalone, offline Gradio app that permanently merges one or more LoRA
files into a base diffusion model checkpoint (Krea 2, Z-Image Turbo, Flux,
SDXL-Illustrious, SD 1.5, ...).
"""

from __future__ import annotations

import os
import re
import traceback
from datetime import datetime

import gradio as gr
import torch

from lora_merge import (
    DTYPE_MAP,
    LoraSpec,
    check_compatibility,
    merge_all,
    validate_checkpoint,
)

MAX_LORAS = 8
COMPUTE_DTYPES = ["fp32", "fp16", "bf16"]
OUTPUT_DTYPES = list(DTYPE_MAP.keys())

# Gradio moved the `css` argument from Blocks() to launch() in v6.0.
# Passing it to the wrong one either errors or gets silently ignored,
# depending on version, so detect which API this install uses.
try:
    _GRADIO_MAJOR = int(gr.__version__.split(".")[0])
except Exception:
    _GRADIO_MAJOR = 0  # unknown -> assume older (pre-6.0) API as the safer default

CYBERPUNK_CSS = """
/* ========= REKTY AI TOOLS — NEON GLASS (safe fallback) ========= */
:root {
    --neon: #00f0ff;
    --glow: 0 0 10px #00f0ff, 0 0 22px rgba(0,240,255,0.45);
    --dark: #060b18;
    --panel: rgba(10, 18, 40, 0.58);
}

body, .gradio-container {
    background: var(--dark) !important;
    color: #e0f8ff !important;
    font-family: 'Share Tech Mono', 'Consolas', monospace !important;
}

/* ---- title ---- */
#main_title {
    color: var(--neon) !important;
    text-shadow: var(--glow);
    text-align: center !important;
    font-size: 2.2em !important;
    font-weight: 900;
    letter-spacing: 3px;
    text-transform: uppercase;
    padding: 12px 0 8px;
    border-bottom: 1px solid rgba(0,240,255,0.3);
}

/* ---- text & input fields ---- */
textarea, input[type="text"], .gr-textbox textarea, .gr-input {
    background: rgba(4, 8, 22, 0.85) !important;
    border: 1px solid rgba(0,240,255,0.3) !important;
    color: #d0f5ff !important;
    border-radius: 10px !important;
    font-family: 'Share Tech Mono', monospace !important;
    transition: border-color 0.2s, box-shadow 0.2s;
}
textarea:focus, input[type="text"]:focus {
    border-color: var(--neon) !important;
    box-shadow: var(--glow) !important;
}

/* ---- buttons ---- */
button, .gr-button {
    background: linear-gradient(135deg, rgba(0,240,255,0.1), rgba(168,85,247,0.1)) !important;
    border: 1px solid rgba(0,240,255,0.4) !important;
    color: #c0f4ff !important;
    border-radius: 10px !important;
    text-transform: uppercase;
    letter-spacing: 1px;
    transition: all 0.22s ease !important;
}
button:hover, .gr-button:hover {
    background: linear-gradient(135deg, #00f0ff, #a855f7) !important;
    color: #000 !important;
    box-shadow: 0 0 24px rgba(0,240,255,0.55) !important;
}
button[variant="primary"], .gr-button.primary, button.primary {
    background: linear-gradient(135deg, #00f0ff, #a855f7, #ff2d95) !important;
    color: #000 !important;
    font-weight: 700;
    border: none !important;
    box-shadow: 0 0 20px rgba(0,240,255,0.35);
}
button[variant="primary"]:hover, .gr-button.primary:hover {
    box-shadow: 0 0 36px rgba(0,240,255,0.75) !important;
    transform: translateY(-1px);
}

/* ---- slider ---- */
input[type=range] {
    -webkit-appearance: none;
    height: 6px !important;
    background: linear-gradient(90deg, #00f0ff, #a855f7, #ff2d95) !important;
    border-radius: 6px !important;
}
input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 18px; height: 18px;
    background: #fff !important;
    border: 2px solid var(--neon);
    border-radius: 50% !important;
    box-shadow: var(--glow);
    cursor: pointer;
}

/* ---- section headings ---- */
h3 {
    color: var(--neon) !important;
    border-left: 3px solid var(--neon);
    padding-left: 10px;
    text-shadow: 0 0 10px rgba(0,240,255,0.6);
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* ---- labels ---- */
label, .gr-checkbox label span, .gr-radio label {
    color: #9fdcff !important;
    font-weight: 600 !important;
}

/* ---- checkboxes & radios ---- */
input[type="checkbox"], input[type="radio"] { accent-color: var(--neon); }

/* ---- author footer ---- */
#author_footer {
    position: fixed;
    top: 8px; left: 12px;
    z-index: 1000;
    background: rgba(6,11,24,0.85);
    padding: 4px 12px;
    border: 1px solid #aaa;
    border-radius: 6px;
}
#author_footer p {
    margin: 0;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
    background: linear-gradient(180deg, #fff 0%, #ddd 40%, #999 60%, #ccc 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
"""

BLOCKS_CSS_KWARGS = {"css": CYBERPUNK_CSS} if _GRADIO_MAJOR < 6 else {}
LAUNCH_CSS_KWARGS = {"css": CYBERPUNK_CSS} if _GRADIO_MAJOR >= 6 else {}


# --------------------------------------------------------------------------- #
# UI callbacks
# --------------------------------------------------------------------------- #

def _file_path(f):
    return f.name if hasattr(f, "name") else f


def _split_paths(text):
    if not text:
        return []
    return [p.strip().strip('"').strip("'") for p in re.split(r"[\n,;]+", text) if p.strip()]


def _resolve_base(base_file, base_path):
    if base_path and base_path.strip():
        return base_path.strip().strip('"')
    if base_file is not None:
        return _file_path(base_file)
    return None


def _resolve_loras(lora_files, lora_paths):
    paths = _split_paths(lora_paths)
    if paths:
        return paths
    return [_file_path(f) for f in (lora_files or [])]


def on_lora_files_change(files, path_text):
    """Show one slider/label pair per LoRA file (upload or path text), hide the rest."""
    total = _resolve_loras(files, path_text)
    updates = []
    for i in range(MAX_LORAS):
        if i < len(total):
            name = os.path.basename(total[i])
            updates.append(gr.update(visible=True, label=f"Weight — {name}", value=1.0))
        else:
            updates.append(gr.update(visible=False))
    return updates


def on_check_compatibility(base_file, lora_files, base_path, lora_paths):
    base = _resolve_base(base_file, base_path)
    loras = _resolve_loras(lora_files, lora_paths)
    if base is None:
        return "⚠️ Please load a base model first."
    if not loras:
        return "⚠️ Please load at least one LoRA file."

    lines = [f"Base model: {os.path.basename(base)}", ""]
    try:
        for lora_path in loras:
            report = check_compatibility(base, lora_path)
            total = len(report.matched) + len(report.unmatched) + len(report.shape_mismatches)
            lines.append(f"— {report.lora_file} —")
            lines.append(f"  matched:          {len(report.matched)}/{total}")
            lines.append(f"  unmatched:        {len(report.unmatched)}")
            lines.append(f"  shape mismatches: {len(report.shape_mismatches)}")
            if report.unmatched:
                sample = report.unmatched[:5]
                lines.append(f"  unmatched sample: {sample}")
            if report.shape_mismatches:
                sample = report.shape_mismatches[:5]
                lines.append(f"  shape mismatch sample: {sample}")
            if len(report.matched) == 0:
                lines.append("  ❌ No layers matched — this LoRA is likely NOT compatible with this base model.")
            elif report.unmatched or report.shape_mismatches:
                lines.append("  ⚠️ Partial match — merge will proceed but some layers will be skipped.")
            else:
                lines.append("  ✅ Full match — safe to merge.")
            lines.append("")
    except Exception as e:
        return "❌ Error checking compatibility:\n" + "".join(traceback.format_exception(e))

    return "\n".join(lines)


def on_merge(
    base_file,
    lora_files,
    w1, w2, w3, w4, w5, w6, w7, w8,
    compute_dtype_label,
    output_dtype_label,
    device_label,
    output_dir,
    output_name,
    base_path,
    lora_paths,
    progress=gr.Progress(track_tqdm=False),
):
    base = _resolve_base(base_file, base_path)
    loras = _resolve_loras(lora_files, lora_paths)
    if base is None:
        return "⚠️ Please load a base model first.", None
    if not loras:
        return "⚠️ Please load at least one LoRA file.", None

    weights = [w1, w2, w3, w4, w5, w6, w7, w8][: len(loras)]

    device = "cuda" if (device_label == "cuda" and torch.cuda.is_available()) else "cpu"
    compute_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[compute_dtype_label]
    out_dtype = DTYPE_MAP[output_dtype_label]

    os.makedirs(output_dir, exist_ok=True)
    name = output_name.strip() or f"merged_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if not name.endswith(".safetensors"):
        name += ".safetensors"
    output_path = os.path.join(output_dir, name)

    log_lines = [f"Device: {device}, compute precision: {compute_dtype_label}"]
    specs = []
    for lora_path, w in zip(loras, weights):
        specs.append((lora_path, w))
        log_lines.append(f"LoRA: {os.path.basename(lora_path)} @ {w}")
    log_lines.append("")

    def cb(msg):
        log_lines.append(msg)
        progress(0.05, desc="Merging...")

    try:
        spec_list = [LoraSpec(path=p, weight=float(w)) for p, w in specs]
        reports = merge_all(
            base,
            spec_list,
            output_path,
            out_dtype=out_dtype,
            compute_dtype=compute_dtype,
            progress_cb=cb,
        )
    except Exception as e:
        return "\n".join(log_lines) + "\n❌ Error during merge:\n" + "".join(traceback.format_exception(e)), None

    total_matched = sum(len(r.matched) for r in reports)
    total_unmatched = sum(len(r.unmatched) for r in reports)
    total_shape = sum(len(r.shape_mismatches) for r in reports)
    for r in reports:
        log_lines.append(
            f"{r.lora_file}: matched {len(r.matched)}, unmatched {len(r.unmatched)}, "
            f"shape mismatches {len(r.shape_mismatches)}"
        )
    log_lines.append("Done.")
    log_lines.append(f"\nTotals — matched: {total_matched}, unmatched: {total_unmatched}, shape mismatches: {total_shape}")
    if total_unmatched or total_shape:
        log_lines.append("⚠️ Some LoRA layers were skipped. The merge still completed, but review the numbers above.")

    return "\n".join(log_lines), output_path


def on_check_file(check_file, check_path, deep):
    path = check_path.strip().strip('"') if check_path and check_path.strip() else None
    if path is None and check_file is not None:
        path = _file_path(check_file)
    if path is None:
        return "⚠️ Please load a file or type its path."
    try:
        ok, report = validate_checkpoint(path, deep=deep, progress_cb=lambda m: None)
        return report
    except Exception as e:
        return "❌ Error checking file:\n" + "".join(traceback.format_exception(e))


# --------------------------------------------------------------------------- #
# UI layout
# --------------------------------------------------------------------------- #

with gr.Blocks(title="AI Checkpoint LoRA Merger", **BLOCKS_CSS_KWARGS) as demo:
    gr.Markdown(
        "# AI Checkpoint LoRA Merger\n"
        "Permanently bake one or more LoRAs into a base checkpoint "
        "(Krea 2 / Z-Image Turbo / Flux 1 & 2 / SDXL-Illustrious / SD 1.5 ...). "
        "Fully offline — nothing here calls the internet.",
        elem_id="main_title",
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Load files")
            gr.Markdown(
                "**Cara isi path (bukan upload):** buka Windows Explorer → klik kanan file → "
                "**\"Copy as path\"** → paste di kolom di bawah → hapus tanda kutip `\"` di awal/akhir. "
                "Contoh: `D:\\models\\checkpoint.safetensors`"
            )
            base_file = gr.File(
                label="Base model (upload)",
                file_types=[".safetensors", ".ckpt", ".pt", ".pth", ".gguf"],
            )
            base_path = gr.Textbox(
                label="…atau tempel path base model di sini (Cara: klik kanan file → Copy as path → paste/tempel di kolom bawah)",
                placeholder=r'D:\models\checkpoint.safetensors',
            )
            lora_files = gr.File(
                label="LoRA file(s) (upload)",
                file_types=[".safetensors", ".pt", ".pth", ".ckpt"],
                file_count="multiple",
            )
            lora_paths = gr.Textbox(
                label="…atau tempel path LoRA di kolom bawah (Cara: klik kanan file → Copy as path → paste/tempel). Lebih dari 1 = pisah dengan enter",
                placeholder="D:\\models\\lora1.safetensors\nD:\\models\\lora2.safetensors",
            )

            gr.Markdown("### 2. LoRA weights")
            weight_sliders = []
            for i in range(MAX_LORAS):
                s = gr.Slider(
                    minimum=-2.0, maximum=2.0, value=1.0, step=0.05,
                    label=f"Weight — LoRA {i + 1}", visible=False,
                )
                weight_sliders.append(s)

            lora_files.change(
                fn=on_lora_files_change,
                inputs=[lora_files, lora_paths],
                outputs=weight_sliders,
            )
            lora_paths.change(
                fn=on_lora_files_change,
                inputs=[lora_files, lora_paths],
                outputs=weight_sliders,
            )

            gr.Markdown("### 3. Settings")
            compute_dtype = gr.Radio(COMPUTE_DTYPES, value="fp32", label="Compute precision (during merge math)")
            output_dtype = gr.Radio(OUTPUT_DTYPES, value="keep original", label="Output precision")
            device_choice = gr.Radio(["cpu", "cuda"], value="cpu", label="Device (cuda requires a working GPU + CUDA torch build)")
            output_dir = gr.Textbox(label="Output folder", value="./output", placeholder="./output")
            output_name = gr.Textbox(label="Output filename (without extension optional)", placeholder="merged_model")

        with gr.Column(scale=1):
            gr.Markdown("### 4. Check & merge")
            check_btn = gr.Button("Check compatibility (dry run)")
            compat_output = gr.Textbox(label="Compatibility report", lines=14, interactive=False)

            merge_btn = gr.Button("Merge & Save", variant="primary")
            merge_log = gr.Textbox(label="Merge log", lines=16, interactive=False)
            merged_file = gr.File(label="Merged model output", interactive=False)

            gr.Markdown("### 5. Tools — check output file")
            check_file = gr.File(label="Checkpoint file (upload)", file_types=[".safetensors", ".ckpt", ".pt", ".pth", ".gguf"])
            check_path = gr.Textbox(
                label="…atau tempel path file di kolom bawah (klik kanan → Copy as path → paste/tempel)",
                placeholder=r"D:\models\file.safetensors",
            )
            deep_check = gr.Checkbox(label="Deep check (baca semua tensor — lambat utk file besar)", value=False)
            file_check_btn = gr.Button("Check integrity (broken or not)")
            file_check_output = gr.Textbox(label="Check report", lines=12, interactive=False)

    check_btn.click(
        fn=on_check_compatibility,
        inputs=[base_file, lora_files, base_path, lora_paths],
        outputs=[compat_output],
    )

    merge_btn.click(
        fn=on_merge,
        inputs=[base_file, lora_files, *weight_sliders, compute_dtype, output_dtype, device_choice, output_dir, output_name, base_path, lora_paths],
        outputs=[merge_log, merged_file],
    )

    file_check_btn.click(
        fn=on_check_file,
        inputs=[check_file, check_path, deep_check],
        outputs=[file_check_output],
    )

    gr.Markdown("Author: Raxephion · rekty anjany", elem_id="author_footer")

if __name__ == "__main__":
    demo.launch(inbrowser=True, **LAUNCH_CSS_KWARGS)
