"""
Krea 2 Turbo LoRA Merger
------------------------
Standalone, offline Gradio app that permanently merges one or more LoRA
files into a base diffusion model checkpoint (designed for Krea 2 Turbo,
but works on any safetensors DiT/UNet checkpoint with compatible LoRA
naming conventions).

Run with:  python app.py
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
/* --- CYBERPUNK HUD STYLES --- */
:root {
    --neon-blue: #00ffff;
    --neon-glow: 0 0 8px #00ffff, 0 0 16px #00ffff;
    --bg-black: #000000;
}
/* GLOBAL BACKGROUND */
body, .gradio-container {
    background: var(--bg-black) !important;
    color: var(--neon-blue) !important;
    font-family: 'Share Tech Mono', monospace !important;
}
/* MAIN TITLE */
#main_title {
    color: var(--neon-blue) !important;
    text-shadow: var(--neon-glow);
    text-align: center;
    font-size: 3em !important;
    border-bottom: 1px solid var(--neon-blue);
    padding-bottom: 8px;
}
/* TEXTBOXES */
textarea, input[type="text"], .gr-textbox, .gr-input {
    background: var(--bg-black) !important;
    border: 1px solid var(--neon-blue) !important;
    color: var(--neon-blue) !important;
    text-shadow: var(--neon-glow);
    font-family: 'Share Tech Mono', monospace !important;
    border-radius: 0 !important;
    box-shadow: inset 0 0 12px #003333;
}
/* OUTPUT + INPUT TEXTAREAS */
#danika_output textarea, #user_input textarea {
    background: var(--bg-black) !important;
    color: var(--neon-blue) !important;
    border: 1px solid var(--neon-blue) !important;
    text-shadow: var(--neon-glow);
    font-size: 15px !important;
    box-shadow: inset 0 0 20px #002222;
}
/* BUTTONS */
button, .gr-button {
    background: var(--bg-black) !important;
    border: 1px solid var(--neon-blue) !important;
    color: var(--neon-blue) !important;
    text-shadow: var(--neon-glow);
    border-radius: 0 !important;
    transition: all 0.2s ease-in-out;
}
button:hover, .gr-button:hover {
    background: var(--neon-blue) !important;
    color: var(--bg-black) !important;
    text-shadow: none !important;
    box-shadow: 0 0 20px #00ffff;
}
/* ACCORDIONS & BOXES */
.gr-accordion, .gr-box {
    background: var(--bg-black) !important;
    border: 1px solid var(--neon-blue) !important;
    color: var(--neon-blue) !important;
    text-shadow: var(--neon-glow);
    border-radius: 0 !important;
}
/* SLIDERS */
input[type=range]::-webkit-slider-thumb {
    background: var(--neon-blue) !important;
    box-shadow: var(--neon-glow);
}
input[type=range]::-webkit-slider-runnable-track {
    background: #003333 !important;
    border: 1px solid var(--neon-blue);
}
/* LABELS */
h3, label, .gr-checkbox label span {
    color: var(--neon-blue) !important;
    text-shadow: var(--neon-glow);
    font-weight: 600;
    text-transform: uppercase;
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
            base_file = gr.File(
                label="Base model (upload)",
                file_types=[".safetensors", ".ckpt", ".pt", ".pth", ".gguf"],
            )
            base_path = gr.Textbox(
                label="…atau isi path lokal base model (rekomendasi utk file besar / upload gagal)",
                placeholder=r"D:\models\checkpoint.safetensors",
            )
            lora_files = gr.File(
                label="LoRA file(s) (upload)",
                file_types=[".safetensors", ".pt", ".pth", ".ckpt"],
                file_count="multiple",
            )
            lora_paths = gr.Textbox(
                label="…atau isi path lokal LoRA (pisah dengan newline/koma)",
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

if __name__ == "__main__":
    demo.launch(inbrowser=True, **LAUNCH_CSS_KWARGS)
