"""
lora_merge.py

Generic checkpoint LoRA merger. Bakes one or more LoRA files into a base
diffusion checkpoint and saves a standalone merged file.

Checkpoint containers:
  - .safetensors
  - .ckpt / .pt / .pth / .bin  (pickle via torch.load)
  - .gguf                      (fp16/fp32/bf16 + block-quant via gguf.dequantize)

LoRA math types:
  - standard linear LoRA        lora_down/lora_up (+ .alpha)  or  lora_A/lora_B
  - conv2d LoRA                 same suffixes, 4D down/up tensors
  - LyCORIS LoKr (Kronecker)    lokr_w1/lokr_w2  (+ factorized lokr_*_a/_b)
  - LyCORIS LoHa (Hadamard)     hada_w1_a/hada_w1_b/hada_w2_a/hada_w2_b
  - DoRA (magnitude)            lora_magnitude_vector  or  dora_scale

Key matching runs three strategies in order:
  1. exact      base_name + ".weight"
  2. arch table diffusers-style -> native/AI-Toolkit style (Krea 2 verified table;
                 other architectures fall through to fuzzy because normalize_key
                 strips prefixes repeatedly and both sides collapse to the same
                 canonical form)
  3. fuzzy      normalized key comparison

Architectures handled through the fuzzy path: Krea 2, Flux 1 / Flux 2, SD3,
Hunyuan, SD 1.5 / SDXL (incl. Illustrious derivatives), Z-Image Turbo (any
DiT whose LoRA keys mirror the base module path).

Anything that can't be confidently matched is reported, never guessed.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass
class LoraLayer:
    """A single matched (down, up) LoRA pair for one base weight (linear or conv)."""
    base_key: str
    down: torch.Tensor
    up: torch.Tensor
    alpha: float | None  # None => alpha defaults to rank (scale = 1.0)


@dataclass
class LokrLayer:
    """
    A single matched LyCORIS LoKr pair. delta = kron(w1, w2). Confirmed
    empirically that alpha is NOT applied as alpha/rank for this format; the
    Kronecker product is already scaled as trained.
    """
    base_key: str
    w1: torch.Tensor
    w2: torch.Tensor


@dataclass
class LohaLayer:
    """
    A single matched LyCORIS LoHa pair.
    delta = hadamard(w1a, w1b) @ hadamard(w2a, w2b)^T   (paper formula)
    """
    base_key: str
    w1a: torch.Tensor
    w1b: torch.Tensor
    w2a: torch.Tensor
    w2b: torch.Tensor
    alpha: float | None
    t1: torch.Tensor | None = None
    t2: torch.Tensor | None = None


@dataclass
class DoraLayer:
    """
    DoRA (weight-decomposed LoRA). delta = (up @ down) * scale, then
    new_w = magnitude * (base + delta) / ||base + delta||_row.
    magnitude comes from Kohya's lora_magnitude_vector, or from
    dora_scale (diffusers) as dora_scale * ||base||_row.
    """
    base_key: str
    down: torch.Tensor
    up: torch.Tensor
    alpha: float | None
    magnitude: torch.Tensor  # raw magnitude vector / scalar as stored
    is_diffusers_scale: bool  # True => stored value is dora_scale (needs base norm)


@dataclass
class FusedQkvLayer:
    """
    A LoRA targeting a single Q/K/V projection whose base weight is stored
    fused in one tensor: qkv = cat([q, k, v], dim=0). The LoRA delta is
    placed into the matching contiguous slice of the fused tensor.
    Slice order assumed [q; k; v] — standard for Z-Image and most DiTs.
    """
    base_key: str
    which: str  # "q" | "k" | "v"
    slice_start: int
    slice_end: int
    down: torch.Tensor
    up: torch.Tensor
    alpha: float | None


@dataclass
class MergeReport:
    lora_file: str
    matched: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    shape_mismatches: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Loading helpers (format dispatch by extension)
# --------------------------------------------------------------------------- #

_SAFETENSORS_EXTS = {".safetensors"}
_PICKLE_EXTS = {".ckpt", ".pt", ".pth", ".bin"}
_GGUF_EXTS = {".gguf"}


def _ext(path: str) -> str:
    return Path(path).suffix.lower()


def load_state_dict(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Load a checkpoint into memory, dispatching on file extension."""
    ext = _ext(path)
    if ext in _GGUF_EXTS:
        return load_state_dict_gguf(path, device)
    if ext in _PICKLE_EXTS:
        return load_state_dict_pickle(path, device)
    return load_state_dict_safetensors(path, device)


def load_state_dict_safetensors(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
    state = {}
    with safe_open(path, framework="pt", device=device) as f:
        for key in f.keys():
            state[key] = f.get_tensor(key)
    return state


def load_state_dict_pickle(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
    warnings.warn(
        "Loading a pickle checkpoint (.ckpt/.pt/.pth). These files can execute "
        "arbitrary code on load — only open files you trust.",
        RuntimeWarning,
        stacklevel=2,
    )
    obj = torch.load(path, map_location=device)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    return {k: v for k, v in obj.items() if torch.is_tensor(v)}


def load_state_dict_gguf(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
    from gguf import GGUFReader, GGMLQuantizationType, dequantize

    reader = GGUFReader(path)
    state: dict[str, torch.Tensor] = {}
    problems: list[str] = []
    simple = {
        GGMLQuantizationType.F32: np.float32,
        GGMLQuantizationType.F16: np.float16,
    }

    for t in reader.tensors:
        name = t.name
        qtype = t.tensor_type
        try:
            if qtype == GGMLQuantizationType.BF16:
                # numpy has no bfloat16; gguf stores raw u16 -> bit-cast via torch
                raw = np.ascontiguousarray(np.asarray(t.data, dtype=np.uint16).copy())
                arr = torch.from_numpy(raw).view(torch.bfloat16)
            elif qtype in simple:
                raw = np.ascontiguousarray(np.asarray(t.data, dtype=simple[qtype]).copy())
                arr = torch.from_numpy(raw)
            else:
                raw = np.ascontiguousarray(np.asarray(dequantize(np.asarray(t.data), qtype)).copy())
                arr = torch.from_numpy(raw)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name}: {type(e).__name__}: {e}")
            continue
        state[name] = arr.reshape(tuple(t.shape)).to(device)

    if problems:
        raise RuntimeError(
            "Failed to read some GGUF tensors (unsupported quant type?):\n"
            + "\n".join(problems[:20])
        )
    return state


def load_metadata(path: str) -> dict[str, str] | None:
    """Return the file's metadata header (safetensors/gguf), else None."""
    ext = _ext(path)
    if ext in _PICKLE_EXTS:
        return None
    if ext in _GGUF_EXTS:
        from gguf import GGUFReader

        reader = GGUFReader(path)
        meta: dict[str, str] = {}
        for name in reader.fields:
            try:
                v = reader.gguf_scalar_to_np(reader.fields[name])
                meta[name] = str(v)
            except Exception:  # noqa: BLE001
                continue
        return meta or None
    with safe_open(path, framework="pt", device="cpu") as f:
        return f.metadata()


def peek_keys(path: str, limit: int = 20) -> list[str]:
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
    return keys[:limit]


# --------------------------------------------------------------------------- #
# fp8 scale-convention detection (mult vs div)
# --------------------------------------------------------------------------- #

_FP8_CONVENTION: str | None = None  # None = undetected, else "mult" or "div"


def _plausible_absmax(value: float) -> bool:
    return 0.005 < value < 100.0


def detect_fp8_convention(base_state: dict[str, torch.Tensor], max_samples: int = 3) -> str:
    """
    Some scaled-fp8 checkpoints store dequant = fp8 * scale, others
    fp8 / scale. Sniff a few weight+scale pairs once per base file and
    cache the winning convention. Typical NN weights land in ~0.005..100
    absmax range; the convention that produces plausible values wins.
    """
    global _FP8_CONVENTION
    if _FP8_CONVENTION is not None:
        return _FP8_CONVENTION

    votes: dict[str, int] = {"mult": 0, "div": 0}
    seen = 0
    for key, w in base_state.items():
        if w.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            continue
        skey = key[: -len(".weight")] + ".weight_scale"
        if skey not in base_state:
            continue
        wf = w.to(torch.float32)
        sf = base_state[skey].to(torch.float32)
        if sf.numel() == 1:
            pm = _plausible_absmax((wf * sf).abs().max().item())
            pd = _plausible_absmax((wf / sf.clamp(min=1e-12)).abs().max().item())
        else:
            pm = _plausible_absmax((wf * sf).abs().max().item())
            pd = _plausible_absmax((wf / sf.clamp(min=1e-12)).abs().max().item())
        if pm and not pd:
            votes["mult"] += 1
        elif pd and not pm:
            votes["div"] += 1
        seen += 1
        if seen >= max_samples:
            break

    _FP8_CONVENTION = "mult" if votes["mult"] >= votes["div"] else "div"
    return _FP8_CONVENTION


def reset_fp8_convention() -> None:
    global _FP8_CONVENTION
    _FP8_CONVENTION = None


# --------------------------------------------------------------------------- #
# Key normalization for fuzzy matching (generic, repeated strip)
# --------------------------------------------------------------------------- #

# Longest-first so "....lora_down.weight" strips fully before the generic ".weight".
_STRIP_PREFIXES = sorted([
    "model.diffusion_model.", "diffusion_model.",
    "base_model.model.",
    "lora_unet_", "lora_te1_", "lora_te2_", "lora_te_", "lora_transformer_",
    "lora_cond_", "lora_",
    "text_encoder_2.", "text_encoder.", "cond_stage_model.", "conditioner.", "cond_",
    "transformer.", "unet.",
], key=len, reverse=True)
_STRIP_SUFFIXES = sorted([
    ".weight", ".lora_down.weight", ".lora_up.weight",
    ".lora_A.weight", ".lora_B.weight", ".alpha",
    ".lora_A.default.weight", ".lora_B.default.weight",
    ".lora_magnitude_vector", ".dora_scale",
    ".hada_w1_a", ".hada_w1_b", ".hada_w2_a", ".hada_w2_b", ".hada_t1", ".hada_t2",
    ".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b",
], key=len, reverse=True)


def normalize_key(key: str) -> str:
    """
    Reduce a key to a canonical form so LoRA-side and base-side names compare
    equal even when prefixes/suffixes and dot-vs-underscore conventions differ.

    Strips prefixes repeatedly (a diffusers all-in-one key like
    model.diffusion_model.transformer.transformer_blocks.N... collapses to the
    same canonical string as a LoRA key transformer.transformer_blocks.N...).
    """
    k = key
    changed = True
    while changed:
        changed = False
        for suf in _STRIP_SUFFIXES:
            if k.endswith(suf):
                k = k[: -len(suf)]
                changed = True
                break
        for pre in _STRIP_PREFIXES:
            if k.startswith(pre):
                k = k[len(pre):]
                changed = True
                break
    k = k.lower()
    k = re.sub(r"[._]+", "_", k)
    k = k.strip("_")
    return k


# --------------------------------------------------------------------------- #
# LoRA pair extraction (all supported suffixes)
# --------------------------------------------------------------------------- #

def extract_lora_pairs(lora_state: dict[str, torch.Tensor]) -> dict[str, dict]:
    """
    Group a raw LoRA state dict into {base_name: {role: tensor, ...}}.
    base_name keeps whatever prefix convention the file used.
    """
    pairs: dict[str, dict] = {}
    SUFFIX_ROLES = [
        ("lora_down.weight", "down"),
        ("lora_up.weight", "up"),
        ("lora_A.weight", "down"),
        ("lora_B.weight", "up"),
        ("lora_A.default.weight", "down"),
        ("lora_B.default.weight", "up"),
        ("alpha", "alpha"),
        ("lora_magnitude_vector", "magnitude"),
        ("dora_scale", "dora_scale"),
        ("hada_w1_a", "hada_w1_a"),
        ("hada_w1_b", "hada_w1_b"),
        ("hada_w2_a", "hada_w2_a"),
        ("hada_w2_b", "hada_w2_b"),
        ("hada_t1", "hada_t1"),
        ("hada_t2", "hada_t2"),
        ("lokr_w1", "lokr_w1"),
        ("lokr_w2", "lokr_w2"),
        ("lokr_w1_a", "lokr_w1_a"),
        ("lokr_w1_b", "lokr_w1_b"),
        ("lokr_w2_a", "lokr_w2_a"),
        ("lokr_w2_b", "lokr_w2_b"),
    ]
    for key, tensor in lora_state.items():
        for suffix, role in SUFFIX_ROLES:
            if key.endswith("." + suffix):
                pairs.setdefault(key[: -len("." + suffix)], {})[role] = tensor
                break
    return pairs


# --------------------------------------------------------------------------- #
# Krea 2 specific: diffusers-style -> native/AI-Toolkit-style key translation
# --------------------------------------------------------------------------- #
# Verified against a real Krea 2 Turbo fp8-scaled checkpoint + diffusers LoRA.
# Only fires for keys starting with "transformer." (Krea 2 style). Other
# architectures never match these candidates (their base files lack the
# translated keys) and fall through to the fuzzy path.

_TOP_LEVEL_RENAMES = [
    (re.compile(r"^transformer\.transformer_blocks\.(\d+)\."), r"blocks.\1."),
    (re.compile(r"^transformer\.text_fusion\.layerwise_blocks\.(\d+)\."), r"txtfusion.layerwise_blocks.\1."),
    (re.compile(r"^transformer\.text_fusion\.refiner_blocks\.(\d+)\."), r"txtfusion.refiner_blocks.\1."),
    (re.compile(r"^transformer\.text_fusion\.projector$"), "txtfusion.projector"),
    (re.compile(r"^transformer\.img_in$"), "first"),
    (re.compile(r"^transformer\.final_layer\.linear$"), "last.linear"),
    (re.compile(r"^transformer\.time_embed\.linear_1$"), "tmlp.0"),
    (re.compile(r"^transformer\.time_embed\.linear_2$"), "tmlp.2"),
    (re.compile(r"^transformer\.txt_in\.linear_1$"), "txtmlp.1"),
    (re.compile(r"^transformer\.txt_in\.linear_2$"), "txtmlp.3"),
    (re.compile(r"^transformer\.time_mod_proj$"), "tproj.1"),
]

_COMPONENT_RENAMES = [
    (re.compile(r"\.attn\.to_out\.0$"), ".attn.wo"),
    (re.compile(r"\.attn\.to_q$"), ".attn.wq"),
    (re.compile(r"\.attn\.to_k$"), ".attn.wk"),
    (re.compile(r"\.attn\.to_v$"), ".attn.wv"),
    (re.compile(r"\.attn\.to_gate$"), ".attn.gate"),
    (re.compile(r"\.ff\.up$"), ".mlp.up"),
    (re.compile(r"\.ff\.down$"), ".mlp.down"),
]


def diffusers_to_native(base_name: str) -> str | None:
    if not base_name.startswith("transformer."):
        return None
    translated = base_name
    matched_top = False
    for pattern, repl in _TOP_LEVEL_RENAMES:
        new = pattern.sub(repl, translated)
        if new != translated:
            translated = new
            matched_top = True
            break
    if not matched_top:
        return None
    for pattern, repl in _COMPONENT_RENAMES:
        translated = pattern.sub(repl, translated)
    return translated


def translate_arch_key(base_name: str) -> list[str]:
    """Architecture-specific translations producing alternative base keys.

    - Krea 2  (diffusers-style "transformer.*" keys)
    - Z-Image / generic native style: diffusers exports use
      "....attention.to_out.0", native checkpoints use "....attention.out".
      (Only fires when the base file lacks the exact "to_out.0" key, so
      Flux/SDXL-style checkpoints that do use "to_out.0" are unaffected.)
    """
    krea = diffusers_to_native(base_name)
    if krea is not None:
        return [krea]
    m = re.match(r"^(?:diffusion_model\.|model\.diffusion_model\.)?(.*?)(?:attention\.)to_out\.0$", base_name)
    if m:
        body = m.group(1) + "attention.out"
        return [body]
    return []


_QKV_WHICH = {"to_q": 0, "to_k": 1, "to_v": 2}


def _resolve_fused_qkv(base_name: str, base_shapes: dict[str, tuple]) -> tuple[str, str] | None:
    """
    Map a separate to_q/to_k/to_v LoRA base name onto the fused qkv tensor
    of the same module (if the base checkpoint stores QKV fused).
    Returns (base_key_of_qkv, which) or None.
    """
    m = re.match(r"^(.*\.attention\.)(to_[qkv])$", base_name)
    if not m or m.group(2) not in _QKV_WHICH:
        return None
    prefix, which = m.group(1), m.group(2)
    stripped = re.sub(r"^(?:model\.)?diffusion_model\.", "", prefix + "qkv")
    for pre in ("", "model.", "model.diffusion_model.", "diffusion_model."):
        cand = pre + stripped + ".weight"
        if cand in base_shapes:
            return cand, which
    return None


# --------------------------------------------------------------------------- #
# Base key resolution
# --------------------------------------------------------------------------- #

_COMMON_PREFIXES = ("", "model.diffusion_model.", "diffusion_model.", "transformer.")


def _base_lookup_from_keys(base_keys: list[str]) -> dict[str, str]:
    """normalized_key -> original key, for weight tensors only."""
    return {normalize_key(k): k for k in base_keys if k.endswith(".weight")}


def build_base_lookup(base_state: dict[str, torch.Tensor]) -> dict[str, str]:
    """normalized_key -> original base_state key, for weight tensors only."""
    return _base_lookup_from_keys(list(base_state.keys()))


def _resolve_base_key(base_name: str, base_shapes: dict[str, tuple], base_lookup: dict[str, str]) -> str | None:
    candidate = base_name + ".weight"
    if candidate in base_shapes:
        return candidate

    for translated in translate_arch_key(base_name):
        for prefix in _COMMON_PREFIXES:
            if prefix + translated + ".weight" in base_shapes:
                return prefix + translated + ".weight"

    return base_lookup.get(normalize_key(base_name))


# --------------------------------------------------------------------------- #
# Layer matching
# --------------------------------------------------------------------------- #

def _scale_for(parts: dict, default_alpha: float | None) -> float | None:
    alpha_t = parts.get("alpha")
    if alpha_t is not None:
        return float(alpha_t.item())
    return default_alpha


def match_layers(
    lora_pairs: dict[str, dict],
    base_shapes: dict[str, tuple],
    base_lookup: dict[str, str],
    default_alpha: float | None = None,
) -> tuple[list[object], list[str], list[str]]:
    matched_layers: list[object] = []
    unmatched: list[str] = []
    shape_mismatches: list[str] = []

    for base_name, parts in lora_pairs.items():
        is_lokr = ("lokr_w1" in parts and "lokr_w2" in parts) or (
            "lokr_w1_a" in parts and "lokr_w1_b" in parts
            and "lokr_w2_a" in parts and "lokr_w2_b" in parts)
        is_loha = all(r in parts for r in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"))
        is_dora = ("down" in parts and "up" in parts) and ("magnitude" in parts or "dora_scale" in parts)
        is_lora = "down" in parts and "up" in parts

        if not (is_lokr or is_loha or is_dora or is_lora):
            unmatched.append(base_name + " (incomplete pair)")
            continue

        base_key = _resolve_base_key(base_name, base_shapes, base_lookup)
        if base_key is None:
            qkv = _resolve_fused_qkv(base_name, base_shapes)
            if qkv is not None and is_lora and not is_dora:
                qkv_key, which = qkv
                down, up = parts["down"], parts["up"]
                alpha = _scale_for(parts, default_alpha)
                in_f = down.shape[1]
                qkv_shape = base_shapes[qkv_key]
                if len(qkv_shape) == 2 and qkv_shape[0] == 3 * in_f:
                    slice_start = _QKV_WHICH[which] * in_f
                    slice_end = slice_start + in_f
                    matched_layers.append(FusedQkvLayer(
                        base_key=qkv_key, which=which,
                        slice_start=slice_start, slice_end=slice_end,
                        down=down, up=up, alpha=alpha,
                    ))
                    continue
                shape_mismatches.append(
                    f"{qkv_key}: base{tuple(qkv_shape)} vs lora in {in_f}"
                )
                continue
            unmatched.append(base_name)
            continue

        base_shape = base_shapes[base_key]
        expected_out, expected_in = base_shape[0], base_shape[1] if len(base_shape) > 1 else base_shape[0]
        alpha = _scale_for(parts, default_alpha)

        if is_lokr:
            if "lokr_w1" in parts:
                w1, w2 = parts["lokr_w1"], parts["lokr_w2"]
            else:
                w1 = parts["lokr_w1_a"] @ parts["lokr_w1_b"].T
                w2 = parts["lokr_w2_a"] @ parts["lokr_w2_b"].T
            kron_out = w1.shape[0] * w2.shape[0]
            kron_in = (w1.shape[1] if w1.dim() > 1 else 1) * (w2.shape[1] if w2.dim() > 1 else 1)
            if kron_out != expected_out or kron_in != expected_in:
                shape_mismatches.append(
                    f"{base_key}: base{tuple(base_shape)} vs lokr kron result ({kron_out}, {kron_in}) "
                    f"[w1{tuple(w1.shape)} x w2{tuple(w2.shape)}]"
                )
                continue
            matched_layers.append(LokrLayer(base_key=base_key, w1=w1, w2=w2))
            continue

        if is_loha:
            t1, t2 = parts.get("hada_t1"), parts.get("hada_t2")
            if any(t is not None for t in (t1, t2)) or any(parts[r].dim() > 2 for r in
                                                           ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b")):
                shape_mismatches.append(
                    f"{base_key}: conv LoHa (hada_t/4D tensors) not supported yet"
                )
                continue
            d1 = parts["hada_w1_a"] * parts["hada_w1_b"]   # (out, r)
            d2 = parts["hada_w2_a"] * parts["hada_w2_b"]   # (in, r)
            if d1.shape[0] != expected_out or d2.shape[0] != expected_in or d1.shape[1] != d2.shape[1]:
                shape_mismatches.append(
                    f"{base_key}: base{tuple(base_shape)} vs loha hadamard dims "
                    f"[w1{tuple(parts['hada_w1_a'].shape)} x w2{tuple(parts['hada_w2_a'].shape)}]"
                )
                continue
            matched_layers.append(LohaLayer(
                base_key=base_key, w1a=parts["hada_w1_a"], w1b=parts["hada_w1_b"],
                w2a=parts["hada_w2_a"], w2b=parts["hada_w2_b"], alpha=alpha,
            ))
            continue

        down, up = parts["down"], parts["up"]
        is_conv = down.dim() == 4 or up.dim() == 4
        if is_conv:
            in_ch = down.shape[1]
            out_ch = up.shape[0]
        else:
            in_ch, out_ch = down.shape[1], up.shape[0]
        if out_ch != expected_out or in_ch != expected_in:
            shape_mismatches.append(
                f"{base_key}: base{tuple(base_shape)} vs lora up{tuple(up.shape)}/down{tuple(down.shape)}"
            )
            continue

        if is_dora:
            if "magnitude" in parts:
                magnitude, is_diffusers_scale = parts["magnitude"], False
            else:
                magnitude, is_diffusers_scale = parts["dora_scale"], True
            matched_layers.append(DoraLayer(
                base_key=base_key, down=down, up=up, alpha=alpha,
                magnitude=magnitude, is_diffusers_scale=is_diffusers_scale,
            ))
        else:
            matched_layers.append(LoraLayer(base_key=base_key, down=down, up=up, alpha=alpha))

    return matched_layers, unmatched, shape_mismatches


# --------------------------------------------------------------------------- #
# Delta computation
# --------------------------------------------------------------------------- #

def _lora_delta(down: torch.Tensor, up: torch.Tensor, alpha: float | None,
                user_weight: float, compute_dtype: torch.dtype) -> torch.Tensor:
    rank = down.shape[0]
    scale = (alpha / rank) if alpha is not None else 1.0
    scale *= user_weight
    down = down.to(compute_dtype)
    up = up.to(compute_dtype)
    if down.dim() == 4 or up.dim() == 4:
        # conv2d LoRA: down (rank, in, kh, kw), up (out, rank) or (out, rank, 1, 1)
        kh, kw = down.shape[2], down.shape[3]
        delta = (up.reshape(up.shape[0], -1) @ down.reshape(rank, -1)).reshape(
            up.shape[0], down.shape[1], kh, kw) * scale
    else:
        delta = (up @ down) * scale
    return delta


def _compute_delta(layer: object, user_weight: float, compute_dtype: torch.dtype) -> torch.Tensor:
    if isinstance(layer, LokrLayer):
        w1 = layer.w1.to(compute_dtype)
        w2 = layer.w2.to(compute_dtype)
        return torch.kron(w1, w2) * user_weight
    if isinstance(layer, LohaLayer):
        d1 = (layer.w1a * layer.w1b).to(compute_dtype)   # (out, r)
        d2 = (layer.w2a * layer.w2b).to(compute_dtype)   # (in, r)
        rank = d1.shape[1]
        scale = (layer.alpha / rank) if layer.alpha is not None else 1.0
        return (d1 @ d2.T) * (scale * user_weight)
    if isinstance(layer, DoraLayer):
        return _lora_delta(layer.down, layer.up, layer.alpha, user_weight, compute_dtype)
    return _lora_delta(layer.down, layer.up, layer.alpha, user_weight, compute_dtype)


# --------------------------------------------------------------------------- #
# Merge into base state
# --------------------------------------------------------------------------- #

def _dequant_fp8(w: torch.Tensor, scale: torch.Tensor, convention: str, compute_dtype: torch.dtype) -> torch.Tensor:
    s = scale.to(compute_dtype)
    if convention == "div":
        return (w.to(compute_dtype) / s.clamp(min=1e-12)).float()
    return (w.to(compute_dtype) * s).float()


def _requant_fp8(merged: torch.Tensor, scale: torch.Tensor, convention: str, orig_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_max = 448.0
    max_abs = merged.abs().max()
    if convention == "div":
        new_scale = (fp8_max / max_abs.clamp(min=1e-12))
        requant = (merged * new_scale).clamp(-fp8_max, fp8_max).to(orig_dtype)
    else:
        new_scale = (max_abs / fp8_max).clamp(min=1e-12)
        requant = (merged / new_scale).clamp(-fp8_max, fp8_max).to(orig_dtype)
    new_scale = new_scale.reshape(scale.shape).to(scale.dtype)
    return requant, new_scale


def _place_delta(layer: object, delta: torch.Tensor, base_shape: tuple[int, ...]) -> torch.Tensor:
    if isinstance(layer, FusedQkvLayer):
        full = torch.zeros(base_shape, dtype=delta.dtype, device=delta.device)
        full[layer.slice_start:layer.slice_end] = delta.reshape(layer.slice_end - layer.slice_start, base_shape[1])
        return full
    return delta.reshape(base_shape)


def merge_layer_into_base(
    base_state: dict[str, torch.Tensor],
    layer: object,
    user_weight: float,
    compute_dtype: torch.dtype,
) -> None:
    base_w = base_state[layer.base_key]
    orig_dtype = base_w.dtype
    convention = detect_fp8_convention(base_state)

    is_fp8 = base_w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    scale_key = layer.base_key[: -len(".weight")] + ".weight_scale" if layer.base_key.endswith(".weight") else None
    has_scale = is_fp8 and scale_key is not None and scale_key in base_state

    if has_scale:
        dequantized = _dequant_fp8(base_w, base_state[scale_key], convention, compute_dtype)
    else:
        dequantized = base_w.to(compute_dtype)

    delta = _place_delta(layer, _compute_delta(layer, user_weight, compute_dtype), dequantized.shape)

    if isinstance(layer, DoraLayer):
        wd = dequantized + delta
        row_norm = wd.norm(dim=1, keepdim=True).clamp(min=1e-8)
        mag = layer.magnitude.to(compute_dtype).reshape(-1, 1)
        if layer.is_diffusers_scale:
            if layer.magnitude.numel() == 1:
                mag = mag * dequantized.norm(dim=1, keepdim=True)
            else:
                mag = mag * dequantized.norm(dim=1, keepdim=True)
        merged = mag * (wd / row_norm)
    else:
        merged = dequantized + delta

    if has_scale:
        requant, new_scale = _requant_fp8(merged, base_state[scale_key], convention, orig_dtype)
        base_state[layer.base_key] = requant
        base_state[scale_key] = new_scale
    else:
        base_state[layer.base_key] = merged.to(orig_dtype)


# --------------------------------------------------------------------------- #
# Per-file merge entry points
# --------------------------------------------------------------------------- #

def _lora_default_alpha(metadata: dict[str, str] | None) -> float | None:
    if not metadata:
        return None
    for key in ("lora_alpha", "ss_network_alpha"):
        if key in metadata:
            try:
                return float(metadata[key])
            except (TypeError, ValueError):
                return None
    return None


def merge_lora_file(
    base_state: dict[str, torch.Tensor],
    lora_path: str,
    weight: float,
    compute_dtype: torch.dtype = torch.float32,
    progress_cb: Callable[[str], None] | None = None,
) -> MergeReport:
    """Merge a single LoRA file into base_state IN PLACE. Returns a report."""
    lora_state = load_state_dict(lora_path)
    lora_metadata = load_metadata(lora_path)
    pairs = extract_lora_pairs(lora_state)
    base_lookup = build_base_lookup(base_state)
    base_shapes = {k: v.shape for k, v in base_state.items()}
    default_alpha = _lora_default_alpha(lora_metadata)

    matched, unmatched, shape_mismatches = match_layers(
        pairs, base_shapes, base_lookup, default_alpha=default_alpha
    )

    for i, layer in enumerate(matched):
        merge_layer_into_base(base_state, layer, weight, compute_dtype)
        if progress_cb and i % 25 == 0:
            progress_cb(f"  merged {i}/{len(matched)} layers from {Path(lora_path).name}")

    return MergeReport(
        lora_file=Path(lora_path).name,
        matched=[l.base_key for l in matched],
        unmatched=unmatched,
        shape_mismatches=shape_mismatches,
    )


def check_compatibility(base_path: str, lora_path: str) -> MergeReport:
    """Dry-run: report how many LoRA layers would match, without merging.
    Uses lazy shape reading for safetensors (no full model load)."""
    ext = _ext(base_path)
    if ext in _SAFETENSORS_EXTS:
        with safe_open(base_path, framework="pt", device="cpu") as f:
            base_keys = list(f.keys())
            base_shapes = {k: tuple(f.get_slice(k).get_shape()) for k in base_keys}
        base_lookup = _base_lookup_from_keys(base_keys)
    else:
        base_state = load_state_dict(base_path)
        base_shapes = {k: v.shape for k, v in base_state.items()}
        base_lookup = build_base_lookup(base_state)

    lora_state = load_state_dict(lora_path)
    lora_metadata = load_metadata(lora_path)
    pairs = extract_lora_pairs(lora_state)
    matched, unmatched, shape_mismatches = match_layers(
        pairs, base_shapes, base_lookup, default_alpha=_lora_default_alpha(lora_metadata)
    )
    return MergeReport(
        lora_file=Path(lora_path).name,
        matched=[l.base_key for l in matched],
        unmatched=unmatched,
        shape_mismatches=shape_mismatches,
    )


# --------------------------------------------------------------------------- #
# Save (output is always safetensors)
# --------------------------------------------------------------------------- #

DTYPE_MAP = {
    "keep original": None,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def save_merged(
    base_state: dict[str, torch.Tensor],
    output_path: str,
    out_dtype: torch.dtype | None,
    metadata: dict[str, str] | None = None,
) -> None:
    if out_dtype is not None:
        # Never downcast already-quantized (fp8) tensors -- only convert
        # regular floating point weights to the requested output precision.
        base_state = {
            k: (v.to(out_dtype) if v.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2) else v)
            for k, v in base_state.items()
        }
    # safetensors requires contiguous tensors
    base_state = {k: v.contiguous() for k, v in base_state.items()}
    save_file(base_state, output_path, metadata=metadata)


# --------------------------------------------------------------------------- #
# Checkpoint integrity check
# --------------------------------------------------------------------------- #

def validate_checkpoint(
    path: str,
    deep: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """
    Check a checkpoint file for structural integrity.

    Quick check (header-only, fast even for 30 GB files):
      - file opens as safetensors, header parses
      - every declared tensor has valid data_offsets
      - tensors are contiguous (no gaps) and fully cover the data section
        (catches truncated uploads / corrupt merges)

    Deep check: additionally reads every tensor fully.

    Returns (is_ok, report_text).
    """
    size = os.path.getsize(path)
    lines = [f"File: {path}", f"Size: {size / (1024 ** 2):.1f} MB", ""]

    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
    except Exception as e:  # noqa: BLE001
        lines.append(f"❌ BROKEN — cannot open safetensors header:\n  {e}")
        return False, "\n".join(lines)
    lines.append(f"Header OK — tensor count: {len(keys)}")

    try:
        with open(path, "rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(header_len).decode())
    except Exception as e:  # noqa: BLE001
        lines.append(f"❌ BROKEN — cannot parse header:\n  {e}")
        return False, "\n".join(lines)
    data_start = 8 + header_len

    offsets = []
    for k in keys:
        try:
            s, e = header[k]["data_offsets"]
        except KeyError:
            lines.append(f"❌ BROKEN — header has no entry for tensor '{k}'")
            return False, "\n".join(lines)
        if not (0 <= s <= e):
            lines.append(f"❌ BROKEN — tensor '{k}' has invalid data_offsets {[s, e]}")
            return False, "\n".join(lines)
        offsets.append((s, e, k))
    offsets.sort()

    prev = 0
    gaps = 0
    for s, e, k in offsets:
        if s != prev:
            gaps += 1
        prev = max(prev, e)
    last_abs_end = data_start + prev

    if last_abs_end != size:
        lines.append(
            f"❌ BROKEN — data coverage mismatch: tensors end at {last_abs_end} "
            f"but file size is {size} (truncated or trailing data)"
        )
        return False, "\n".join(lines)
    if gaps:
        lines.append(f"⚠️ WARNING — {gaps} gap(s) in tensor data (some readers may reject this)")
    else:
        lines.append("Data section: contiguous, fully covers file ✅")

    # dtype / shape summary
    dtypes: dict[str, int] = {}
    for k in keys:
        d = header[k]["dtype"]
        dtypes[d] = dtypes.get(d, 0) + 1
    lines.append(f"Dtypes: {dtypes}")

    if deep:
        if progress_cb:
            progress_cb("Deep check: reading all tensors...")
        try:
            with safe_open(path, framework="pt", device="cpu") as f:
                for i, k in enumerate(keys):
                    f.get_tensor(k)
                    if progress_cb and i % 100 == 0:
                        progress_cb(f"  read {i}/{len(keys)} tensors")
        except Exception as e:  # noqa: BLE001
            lines.append(f"❌ BROKEN — failed reading tensor data:\n  {e}")
            return False, "\n".join(lines)
        lines.append("Deep check: all tensors read successfully ✅")

    lines.append("")
    lines.append("✅ OK — checkpoint is valid")
    return True, "\n".join(lines)


# --------------------------------------------------------------------------- #
# Streaming merge for large .safetensors bases (memory-efficient)
# --------------------------------------------------------------------------- #
# Loads the base tensor-by-tensor via lazy safe_open, applies matched LoRA
# layers to each tensor, and writes the output safetensors incrementally.
# Peak RAM stays ~ one tensor plus the small LoRA files, so multi-GB
# checkpoints merge on machines with little free RAM.

_TORCH_TO_SAFE = {
    torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16",
    torch.float64: "F64",
    torch.float8_e4m3fn: "F8_E4M3", torch.float8_e5m2: "F8_E5M2",
    torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
    torch.uint8: "U8", torch.uint16: "U16", torch.uint32: "U32", torch.uint64: "U64",
    torch.bool: "BOOL",
}
_SAFE_ELEM_SIZE = {
    "F32": 4, "F16": 2, "BF16": 2, "F64": 8,
    "F8_E4M3": 1, "F8_E5M2": 1,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U8": 1, "U16": 2, "U32": 4, "U64": 8, "BOOL": 1,
}


def _tensor_to_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().tobytes()
    if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return t.view(torch.uint8).numpy().tobytes()
    return t.numpy().tobytes()


def _detect_fp8_convention_streaming(w: torch.Tensor, s: torch.Tensor) -> str:
    global _FP8_CONVENTION
    if _FP8_CONVENTION is not None:
        return _FP8_CONVENTION
    wf = w.to(torch.float32)
    sf = s.to(torch.float32)
    pm = _plausible_absmax((wf * sf).abs().max().item())
    pd = _plausible_absmax((wf / sf.clamp(min=1e-12)).abs().max().item())
    _FP8_CONVENTION = "mult" if (pm and not pd) else ("div" if (pd and not pm) else "mult")
    return _FP8_CONVENTION


def _merge_tensor_streaming(
    t: torch.Tensor,
    layers: list[tuple[object, float]],
    compute_dtype: torch.dtype,
    has_scale: bool,
    scale_tensor: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Merge all layers into one base tensor. Returns (tensor, updated_scale_or_None)."""
    orig_dtype = t.dtype
    if has_scale and scale_tensor is not None:
        convention = _detect_fp8_convention_streaming(t, scale_tensor)
        dequantized = _dequant_fp8(t, scale_tensor, convention, compute_dtype)
    else:
        dequantized = t.to(compute_dtype)

    for layer, user_weight in layers:
        delta = _place_delta(layer, _compute_delta(layer, user_weight, compute_dtype), dequantized.shape)
        if isinstance(layer, DoraLayer):
            wd = dequantized + delta
            row_norm = wd.norm(dim=1, keepdim=True).clamp(min=1e-8)
            mag = layer.magnitude.to(compute_dtype).reshape(-1, 1)
            if layer.is_diffusers_scale:
                mag = mag * dequantized.norm(dim=1, keepdim=True)
            dequantized = mag * (wd / row_norm)
        else:
            dequantized = dequantized + delta

    if has_scale and scale_tensor is not None:
        requant, new_scale = _requant_fp8(dequantized, scale_tensor, convention, orig_dtype)
        return requant, new_scale
    return dequantized.to(orig_dtype), None


def _write_safetensors_streaming(path: str, plan: list[tuple[str, tuple, str, Callable[[], bytes]]],
                                 metadata: dict[str, str] | None) -> None:
    """plan entries: (key, shape, dtype_str, get_bytes). Writes header then streams data.
    Tensors are packed CONTIGUOUSLY (no alignment gaps) — safetensors rejects
    files whose data section has gaps, and the Rust reader requires the last
    tensor to end exactly at the data-section length."""
    padded_len = 8
    entries = []
    for _ in range(8):
        cur = 0
        entries = []
        for key, shape, dtype_str, _get in plan:
            nbytes = math.prod(shape) * _SAFE_ELEM_SIZE[dtype_str]
            entries.append((key, shape, dtype_str, cur, cur + nbytes))
            cur += nbytes
        header = {"__metadata__": metadata} if metadata else {}
        for key, shape, dtype_str, begin, end in entries:
            header[key] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [begin, end]}
        raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
        new_padded = (len(raw) + 7) & ~7
        if new_padded == padded_len:
            break
        padded_len = new_padded
    raw = raw + b" " * (padded_len - len(raw))
    data_start = 8 + padded_len

    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", padded_len))
        fh.write(raw)
        for (key, shape, dtype_str, begin, end), (_, _, _, get_bytes) in zip(entries, plan):
            abs_begin = data_start + begin
            if fh.tell() != abs_begin:
                raise RuntimeError(f"safetensors writer misaligned at {key}: at {fh.tell()} want {abs_begin}")
            data = get_bytes()
            if len(data) != end - begin:
                raise RuntimeError(
                    f"safetensors writer size mismatch at {key}: planned {end - begin} bytes, got {len(data)}"
                )
            fh.write(data)


def merge_multiple_loras_streaming(
    base_path: str,
    lora_specs: list[LoraSpec],
    output_path: str,
    out_dtype: torch.dtype | None = None,
    compute_dtype: torch.dtype = torch.float32,
    progress_cb: Callable[[str], None] | None = None,
) -> list[MergeReport]:
    """Memory-efficient merge for large .safetensors base checkpoints."""
    if _ext(base_path) not in _SAFETENSORS_EXTS:
        raise ValueError("Streaming merge only supports .safetensors bases")

    if progress_cb:
        progress_cb(f"Reading base header: {base_path}")
    base = safe_open(base_path, framework="pt", device="cpu")
    base_keys = list(base.keys())
    base_shapes = {k: tuple(base.get_slice(k).get_shape()) for k in base_keys}
    base_lookup = _base_lookup_from_keys(base_keys)
    base_metadata = base.metadata() or {}

    per_base: dict[str, list[tuple[object, float]]] = {}
    reports: list[MergeReport] = []
    for spec in lora_specs:
        if progress_cb:
            progress_cb(f"Merging {Path(spec.path).name} (weight={spec.weight}) ...")
        lora_state = load_state_dict(spec.path)
        lora_metadata = load_metadata(spec.path)
        pairs = extract_lora_pairs(lora_state)
        matched, unmatched, shape_mm = match_layers(
            pairs, base_shapes, base_lookup, default_alpha=_lora_default_alpha(lora_metadata)
        )
        for layer in matched:
            per_base.setdefault(layer.base_key, []).append((layer, spec.weight))
        reports.append(MergeReport(
            lora_file=Path(spec.path).name,
            matched=[l.base_key for l in matched],
            unmatched=unmatched,
            shape_mismatches=shape_mm,
        ))
        if progress_cb:
            progress_cb(
                f"  -> {len(matched)} matched, {len(unmatched)} unmatched, "
                f"{len(shape_mm)} shape mismatch"
            )

    reset_fp8_convention()
    pending_scale: dict[str, torch.Tensor] = {}
    emitted_scales: set[str] = set()
    plan: list[tuple[str, tuple, str, Callable[[], bytes]]] = []

    def apply_out_dtype(t: torch.Tensor) -> torch.Tensor:
        if out_dtype is not None and t.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            return t.to(out_dtype)
        return t

    def out_dtype_str(slice_) -> str:
        # slice_.get_dtype() returns the safetensors dtype STRING (e.g. "F32", "BF16")
        base_dt = slice_.get_dtype()
        if out_dtype is not None and base_dt not in ("F8_E4M3", "F8_E5M2"):
            return _TORCH_TO_SAFE[out_dtype]
        return base_dt

    def make_bytes_for(key: str, base_slice) -> Callable[[], bytes]:
        layers = per_base.get(key)
        scale_key = (key[: -len(".weight")] + ".weight_scale") if key.endswith(".weight") else None
        has_scale = bool(layers) and scale_key is not None and scale_key in base_shapes
        has_scale = has_scale and base_slice.get_slice(key).get_dtype() in ("F8_E4M3", "F8_E5M2")

        def get_bytes():
            t = base_slice.get_tensor(key)
            if layers:
                scale_t = None
                if has_scale:
                    scale_t = base_slice.get_tensor(scale_key)
                t, new_scale = _merge_tensor_streaming(t, layers, compute_dtype, has_scale, scale_t)
                if new_scale is not None:
                    pending_scale[scale_key] = new_scale
            return _tensor_to_bytes(apply_out_dtype(t))
        return get_bytes

    def make_scale_bytes_for(scale_key: str, base_slice) -> Callable[[], bytes]:
        def get_bytes():
            t = pending_scale.pop(scale_key, None)
            if t is None:
                t = base_slice.get_tensor(scale_key)
            return _tensor_to_bytes(apply_out_dtype(t))
        return get_bytes

    # Base tensors read lazily during write; open a single reader for the write pass.
    base = safe_open(base_path, framework="pt", device="cpu")
    for key in base_keys:
        if key in emitted_scales:
            continue
        scale_key = (key[: -len(".weight")] + ".weight_scale") if key.endswith(".weight") else None
        sk = base.get_slice(key)
        dtype_str = out_dtype_str(sk)
        if scale_key is not None and key in per_base and scale_key in base_shapes:
            # fp8 weight being merged -> emit weight, then its updated scale right after
            plan.append((key, base_shapes[key], dtype_str, make_bytes_for(key, base)))
            sks = base.get_slice(scale_key)
            plan.append((scale_key, base_shapes[scale_key], out_dtype_str(sks),
                         make_scale_bytes_for(scale_key, base)))
            emitted_scales.add(scale_key)
        else:
            plan.append((key, base_shapes[key], dtype_str, make_bytes_for(key, base)))

    if progress_cb:
        progress_cb(f"Writing merged file: {output_path}")
    _write_safetensors_streaming(output_path, plan, base_metadata)
    if progress_cb:
        progress_cb(f"Saved: {output_path}")

    return reports


def merge_all(
    base_path: str,
    lora_specs: list[LoraSpec],
    output_path: str,
    out_dtype: torch.dtype | None = torch.float16,
    compute_dtype: torch.dtype = torch.float32,
    progress_cb: Callable[[str], None] | None = None,
) -> list[MergeReport]:
    """Merge LoRAs into a base checkpoint, choosing streaming (safetensors) or
    in-memory (ckpt/gguf) automatically."""
    if _ext(base_path) in _SAFETENSORS_EXTS:
        return merge_multiple_loras_streaming(
            base_path, lora_specs, output_path,
            out_dtype=out_dtype, compute_dtype=compute_dtype, progress_cb=progress_cb,
        )
    base_state = load_state_dict(base_path)
    metadata = load_metadata(base_path)
    reports: list[MergeReport] = []
    for spec in lora_specs:
        if progress_cb:
            progress_cb(f"Merging {Path(spec.path).name} (weight={spec.weight}) ...")
        report = merge_lora_file(
            base_state=base_state, lora_path=spec.path, weight=spec.weight,
            compute_dtype=compute_dtype, progress_cb=progress_cb,
        )
        reports.append(report)
        if progress_cb:
            progress_cb(
                f"  -> {len(report.matched)} matched, {len(report.unmatched)} unmatched, "
                f"{len(report.shape_mismatches)} shape mismatch"
            )
    save_merged(base_state, output_path, out_dtype=out_dtype, metadata=metadata)
    if progress_cb:
        progress_cb(f"Saved: {output_path}")
    return reports


# --------------------------------------------------------------------------- #
# Multi-LoRA convenience wrapper
# --------------------------------------------------------------------------- #

@dataclass
class LoraSpec:
    """One LoRA file + its merge weight, e.g. LoraSpec('detailer.safetensors', 0.7)."""
    path: str
    weight: float = 0.7


def merge_multiple_loras(
    base_path: str,
    lora_specs: list[LoraSpec],
    output_path: str,
    out_dtype: torch.dtype | None = torch.float16,
    compute_dtype: torch.dtype = torch.float32,
    progress_cb: Callable[[str], None] | None = None,
) -> list[MergeReport]:
    """Merge every LoRA IN ORDER, save one merged checkpoint.
    Auto-selects streaming vs in-memory based on the base format."""
    return merge_all(base_path, lora_specs, output_path,
                     out_dtype=out_dtype, compute_dtype=compute_dtype, progress_cb=progress_cb)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Merge one or more LoRA files into a base checkpoint "
                    "(safetensors/ckpt/gguf input, safetensors output)."
    )
    parser.add_argument("--base", required=True, help="Path to base checkpoint")
    parser.add_argument("--output", required=True, help="Path for merged output (.safetensors)")
    parser.add_argument(
        "--lora",
        action="append",
        nargs=2,
        metavar=("PATH", "WEIGHT"),
        required=True,
        help="LoRA file + weight, e.g. --lora detailer.safetensors 0.7 (repeat for more)",
    )
    parser.add_argument(
        "--dtype",
        choices=list(DTYPE_MAP.keys()),
        default="fp16",
        help="Output precision (default: fp16)",
    )
    args = parser.parse_args()

    specs = [LoraSpec(path=p, weight=float(w)) for p, w in args.lora]

    print(f"Base     : {args.base}")
    for s in specs:
        print(f"LoRA     : {s.path}  (weight={s.weight})")
    print(f"Output   : {args.output}")
    print(f"Precision: {args.dtype}\n")

    all_reports = merge_multiple_loras(
        base_path=args.base,
        lora_specs=specs,
        output_path=args.output,
        out_dtype=DTYPE_MAP[args.dtype],
        progress_cb=print,
    )

    print("\n=== Ringkasan ===")
    for r in all_reports:
        print(f"{r.lora_file}: {len(r.matched)} matched, {len(r.unmatched)} unmatched, "
              f"{len(r.shape_mismatches)} shape mismatch")
        if r.unmatched:
            print(f"  contoh unmatched: {r.unmatched[:5]}")
        if r.shape_mismatches:
            print(f"  contoh shape mismatch: {r.shape_mismatches[:3]}")
