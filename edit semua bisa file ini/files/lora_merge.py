"""
lora_merge.py

Core logic for merging one or more LoRA safetensors files into a base
diffusion model checkpoint (e.g. Krea 2 Turbo), producing a single merged
safetensors file with the LoRA permanently baked into the weights.

Supports the two most common LoRA key-naming conventions found in the wild:
  - "Kohya" / ComfyUI style:   lora_unet_..._lora_down.weight / _lora_up.weight (+ .alpha)
  - "Diffusers / PEFT" style:  ....lora_A.weight / ....lora_B.weight

Because exact key names vary by trainer/tool, key matching is done in two
passes: an exact-match pass, then a normalized fuzzy-match pass. Any LoRA
layers that cannot be matched to a base weight are reported back to the
caller rather than silently dropped, so the user can see what happened
before trusting the merged file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open
from safetensors.torch import save_file


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass
class LoraLayer:
    """A single matched (down, up) LoRA pair for one base weight."""
    base_key: str
    down: torch.Tensor
    up: torch.Tensor
    alpha: float | None  # None => alpha defaults to rank (scale = 1.0)


@dataclass
class LokrLayer:
    """
    A single matched LyCORIS LoKr pair for one base weight. The weight
    update is delta = kron(w1, w2) -- confirmed empirically (see
    check_lokr_scale.py) that alpha is NOT applied as alpha/rank for this
    format; some trainers store a huge sentinel alpha value that is not
    meant to be divided into the delta. The Kronecker product is already
    correctly scaled as stored.
    """
    base_key: str
    w1: torch.Tensor
    w2: torch.Tensor


@dataclass
class MergeReport:
    lora_file: str
    matched: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    shape_mismatches: list[str] = field(default_factory=list)
    # Subset of `matched` that was NOT resolved via exact/renamed/normalized
    # matching, but via generic structural guessing (see canonical_signature
    # below). These are still shape-checked before being accepted, but the
    # name match itself is a best-effort guess -- surfaced separately so the
    # user can review before trusting the merged output.
    structural_matched: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #

def load_state_dict(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Load a .safetensors file fully into memory."""
    state = {}
    with safe_open(path, framework="pt", device=device) as f:
        for key in f.keys():
            state[key] = f.get_tensor(key)
    return state


def load_metadata(path: str) -> dict[str, str] | None:
    """
    Load the __metadata__ header of a safetensors file. Some checkpoints
    (e.g. scaled-fp8 quantized ones) rely on a header like
    '_quantization_metadata' for the inference loader to know how to treat
    the weights -- this must be carried through to a merged output file or
    the merged model can silently load incorrectly.
    """
    with safe_open(path, framework="pt", device="cpu") as f:
        return f.metadata()


def peek_keys(path: str, limit: int = 20) -> list[str]:
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
    return keys[:limit]


# --------------------------------------------------------------------------- #
# Key normalization for fuzzy matching
# --------------------------------------------------------------------------- #

_STRIP_PREFIXES = [
    "lora_unet_", "lora_te_", "lora_transformer_",
    "diffusion_model.", "model.diffusion_model.",
    "base_model.model.", "transformer.",
]
_STRIP_SUFFIXES = [
    ".weight", ".lora_down.weight", ".lora_up.weight",
    ".lora_A.weight", ".lora_B.weight", ".alpha",
    ".lora_A.default.weight", ".lora_B.default.weight",
]


def normalize_key(key: str) -> str:
    """
    Reduce a key to a canonical form so LoRA-side and base-side names can be
    compared even when prefixes/suffixes and dot-vs-underscore conventions
    differ between the two files.
    """
    k = key
    for suf in _STRIP_SUFFIXES:
        if k.endswith(suf):
            k = k[: -len(suf)]
            break
    for pre in _STRIP_PREFIXES:
        if k.startswith(pre):
            k = k[len(pre):]
            break
    # Kohya-style names replace '.' with '_' in the module path -- undo that
    # so both conventions collapse to the same alnum-only representation.
    k = k.lower()
    k = re.sub(r"[._]+", "_", k)
    k = k.strip("_")
    return k


# --------------------------------------------------------------------------- #
# Generic structural matching (works for ANY architecture, not just Krea 2)
# --------------------------------------------------------------------------- #
#
# Different trainers/tools/architectures name the same conceptual component
# differently (e.g. "to_q" vs "wq" vs "q_proj" vs "query"). Rather than
# hand-write a translation table per architecture (as we did for Krea 2),
# this maps common component tokens to a shared canonical vocabulary. Two
# keys that reduce to the same canonical token *set* (with block index
# preserved as a token so different blocks never collide) are treated as
# the same layer -- but ONLY as a last-resort fallback, after exact,
# renamed, and normalized matching have all failed, and ONLY when exactly
# one base key shares that signature. A shape check is still applied
# afterwards as a safety net.

_TOKEN_SYNONYMS = {
    # attention projections
    "q": "q", "wq": "q", "to_q": "q", "q_proj": "q", "query": "q",
    "k": "k", "wk": "k", "to_k": "k", "k_proj": "k", "key": "k",
    "v": "v", "wv": "v", "to_v": "v", "v_proj": "v", "value": "v",
    "o": "o", "wo": "o", "to_out": "o", "out_proj": "o", "proj_out": "o", "out": "o",
    "gate": "gate", "to_gate": "gate",
    # feed-forward / mlp
    "up": "up", "ff_up": "up", "mlp_up": "up", "fc1": "up", "w1": "up", "gate_proj": "up",
    "down": "down", "ff_down": "down", "mlp_down": "down", "fc2": "down", "w2": "down", "down_proj": "down",
    "ff": "mlp", "mlp": "mlp", "feedforward": "mlp", "feed_forward": "mlp",
    # normalization
    "norm": "norm", "layernorm": "norm", "ln": "norm", "layer_norm": "norm",
    # attention block itself
    "attn": "attn", "attention": "attn", "selfattn": "attn", "self_attn": "attn", "crossattn": "attn",
    # containers / block indexing
    "blocks": "blocks", "block": "blocks", "layers": "blocks", "layer": "blocks",
    "transformer_blocks": "blocks", "double_blocks": "blocks", "single_blocks": "sblocks",
    # embeddings / projections
    "embed": "embed", "embedding": "embed", "emb": "embed", "proj": "proj", "linear": "linear",
    "time_embed": "temb", "time_mlp": "temb", "timestep_embedder": "temb",
    "img_in": "imgin", "txt_in": "txtin", "final_layer": "final", "final": "final",
}

# Tokens that are pure format/boilerplate noise -- present in almost every
# key regardless of architecture, so they add no discriminating value and
# are dropped before comparison.
_STRUCTURAL_NOISE_TOKENS = {
    "weight", "lora", "down", "up", "a", "b", "alpha", "default",
    "model", "diffusion", "transformer", "unet", "te", "base",
}


def canonical_signature(key: str) -> frozenset[str]:
    """
    Reduce a key to an order-independent set of canonical tokens (component
    synonyms collapsed, block-index numbers preserved so different blocks
    never collide, pure boilerplate dropped). Used as a last-resort,
    architecture-agnostic matching key.
    """
    # Split on '.' (module hierarchy) and '/' only -- NOT on '_', because the
    # synonym table above is keyed on whole underscore-joined segments like
    # "to_q" / "q_proj" / "lora_down". Splitting on '_' would shred those
    # into meaningless fragments ("to", "q", "proj") that no longer match.
    tokens = re.split(r"[./]+", key.lower())
    canon = []
    for t in tokens:
        if not t:
            continue
        if t.isdigit():
            canon.append(t)  # keep block/layer index verbatim
            continue
        if t in _STRUCTURAL_NOISE_TOKENS:
            continue
        canon.append(_TOKEN_SYNONYMS.get(t, t))
    return frozenset(canon)


# --------------------------------------------------------------------------- #
# LoRA pair extraction (handles both naming conventions)
# --------------------------------------------------------------------------- #

def extract_lora_pairs(lora_state: dict[str, torch.Tensor]) -> dict[str, dict]:
    """
    Group a raw LoRA state dict into {base_name: {"down":..., "up":..., "alpha":...}}
    base_name is the *raw* (un-normalized) key with the down/up/alpha suffix removed,
    so it still carries whatever prefix convention the file used.
    """
    pairs: dict[str, dict] = {}

    for key, tensor in lora_state.items():
        base_name = None
        role = None

        if key.endswith(".lora_down.weight"):
            base_name, role = key[: -len(".lora_down.weight")], "down"
        elif key.endswith(".lora_up.weight"):
            base_name, role = key[: -len(".lora_up.weight")], "up"
        elif key.endswith(".lora_A.weight"):
            base_name, role = key[: -len(".lora_A.weight")], "down"
        elif key.endswith(".lora_B.weight"):
            base_name, role = key[: -len(".lora_B.weight")], "up"
        elif key.endswith(".lora_A.default.weight"):
            base_name, role = key[: -len(".lora_A.default.weight")], "down"
        elif key.endswith(".lora_B.default.weight"):
            base_name, role = key[: -len(".lora_B.default.weight")], "up"
        elif key.endswith(".alpha"):
            base_name, role = key[: -len(".alpha")], "alpha"
        elif key.endswith(".lokr_w1"):
            base_name, role = key[: -len(".lokr_w1")], "lokr_w1"
        elif key.endswith(".lokr_w2"):
            base_name, role = key[: -len(".lokr_w2")], "lokr_w2"
        else:
            continue  # not a LoRA weight we recognize (skip metadata etc.)

        pairs.setdefault(base_name, {})[role] = tensor

    return pairs


# --------------------------------------------------------------------------- #
# Krea 2 specific: diffusers-style -> native/AI-Toolkit-style key translation
# --------------------------------------------------------------------------- #
#
# Verified directly against a real Krea 2 Turbo fp8-scaled checkpoint and a
# diffusers-format LoRA (both key skeletons dumped and cross-checked -- block
# counts, sub-module names, and component names all line up 1:1). This is an
# explicit rule table, not a guess:
#
#   diffusers (LoRA)                          native (base checkpoint)
#   -----------------------------------------  -------------------------------
#   transformer.transformer_blocks.N.*         blocks.N.*
#   transformer.text_fusion.layerwise_blocks.N  txtfusion.layerwise_blocks.N
#   transformer.text_fusion.refiner_blocks.N    txtfusion.refiner_blocks.N
#   transformer.text_fusion.projector           txtfusion.projector
#   transformer.img_in                          first
#   transformer.final_layer.linear              last.linear
#   transformer.time_embed.linear_1/2           tmlp.0 / tmlp.2   (index 1
#                                                 unused in the base; confirmed
#                                                 via exact key dump)
#   transformer.txt_in.linear_1/2               txtmlp.1 / txtmlp.3  (index 0
#                                                 is a norm scale, not a linear;
#                                                 confirmed via exact key dump)
#   transformer.time_mod_proj                    tproj.1   (confirmed correct)
#
#   attn.to_q / to_k / to_v / to_gate           attn.wq / wk / wv / gate
#   attn.to_out.0                               attn.wo
#   ff.up / ff.down                             mlp.up / mlp.down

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
    """
    Translate a diffusers-style Krea 2 LoRA base name into the native/
    AI-Toolkit-style name used by this project's base checkpoints.
    Returns None if base_name doesn't match a known diffusers-style pattern
    (caller should fall back to fuzzy matching in that case).
    """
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




def build_base_lookup(
    base_state: dict[str, torch.Tensor]
) -> tuple[dict[str, str], dict[frozenset[str], list[str]]]:
    """
    Returns (normalized_lookup, structural_index), both for weight tensors only.
      - normalized_lookup: normalize_key(key) -> original base_state key
      - structural_index:  canonical_signature(key) -> [original keys, ...]
        (a list because distinct base keys can share a signature -- e.g. two
        separate norm layers with no other distinguishing tokens -- in which
        case the signature is ambiguous and must NOT be used for matching)
    """
    lookup = {}
    structural: dict[frozenset[str], list[str]] = {}
    for key in base_state.keys():
        if not key.endswith(".weight"):
            continue
        lookup[normalize_key(key)] = key
        sig = canonical_signature(key)
        structural.setdefault(sig, []).append(key)
    return lookup, structural


def _resolve_base_key(
    base_name: str,
    base_state: dict[str, torch.Tensor],
    base_lookup: dict[str, str],
    structural_index: dict[frozenset[str], list[str]] | None = None,
) -> tuple[str | None, str]:
    """
    Shared base-key resolution used by both LoRA and LoKr matching.
    Returns (resolved_key_or_None, method) where method is one of:
    "exact", "renamed", "normalized", "structural", "none".
    """
    candidate = base_name + ".weight"
    if candidate in base_state:
        return candidate, "exact"

    translated = diffusers_to_native(base_name)
    if translated is not None:
        # Try both the bare native name (split checkpoints) and the
        # "model.diffusion_model." prefixed form used by all-in-one
        # checkpoints that bundle the diffusion model + VAE + text
        # encoder(s) into a single file.
        for candidate_prefix in ("", "model.diffusion_model."):
            candidate2 = candidate_prefix + translated + ".weight"
            if candidate2 in base_state:
                return candidate2, "renamed"

    norm = normalize_key(base_name)
    hit = base_lookup.get(norm)
    if hit is not None:
        return hit, "normalized"

    if structural_index is not None:
        sig = canonical_signature(base_name + ".weight")
        if sig:  # an empty signature matches everything -- never usable
            candidates = structural_index.get(sig)
            if candidates and len(candidates) == 1:
                return candidates[0], "structural"

    return None, "none"


def match_layers(
    lora_pairs: dict[str, dict],
    base_state: dict[str, torch.Tensor],
    base_lookup: dict[str, str],
    structural_index: dict[frozenset[str], list[str]] | None = None,
) -> tuple[list[LoraLayer | LokrLayer], list[str], list[str], list[str]]:
    """Returns (matched_layers, unmatched, shape_mismatches, structural_matched_keys)."""
    matched_layers: list[LoraLayer | LokrLayer] = []
    unmatched: list[str] = []
    shape_mismatches: list[str] = []
    structural_matched: list[str] = []

    for base_name, parts in lora_pairs.items():
        is_lokr = "lokr_w1" in parts and "lokr_w2" in parts
        is_lora = "down" in parts and "up" in parts

        if not is_lokr and not is_lora:
            unmatched.append(base_name + " (incomplete pair)")
            continue

        base_key, method = _resolve_base_key(base_name, base_state, base_lookup, structural_index)
        if base_key is None:
            unmatched.append(base_name)
            continue

        base_shape = base_state[base_key].shape
        expected_out, expected_in = base_shape[0], base_shape[1] if len(base_shape) > 1 else base_shape[0]

        if is_lokr:
            w1, w2 = parts["lokr_w1"], parts["lokr_w2"]
            kron_out = w1.shape[0] * w2.shape[0]
            kron_in = (w1.shape[1] if w1.dim() > 1 else 1) * (w2.shape[1] if w2.dim() > 1 else 1)
            if kron_out != expected_out or kron_in != expected_in:
                shape_mismatches.append(
                    f"{base_key}: base{tuple(base_shape)} vs lokr kron result ({kron_out}, {kron_in}) "
                    f"[w1{tuple(w1.shape)} x w2{tuple(w2.shape)}]"
                )
                continue
            matched_layers.append(LokrLayer(base_key=base_key, w1=w1, w2=w2))
            if method == "structural":
                structural_matched.append(base_key)
        else:
            down, up = parts["down"], parts["up"]
            alpha_t = parts.get("alpha")
            alpha = float(alpha_t.item()) if alpha_t is not None else None

            if up.shape[0] != expected_out or down.shape[1] != expected_in:
                shape_mismatches.append(
                    f"{base_key}: base{tuple(base_shape)} vs lora up{tuple(up.shape)}/down{tuple(down.shape)}"
                )
                continue

            matched_layers.append(LoraLayer(base_key=base_key, down=down, up=up, alpha=alpha))
            if method == "structural":
                structural_matched.append(base_key)

    return matched_layers, unmatched, shape_mismatches, structural_matched


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #

def _compute_delta(layer: LoraLayer | LokrLayer, user_weight: float, compute_dtype: torch.dtype) -> torch.Tensor:
    if isinstance(layer, LokrLayer):
        # Confirmed empirically (check_lokr_scale.py): no alpha/rank division
        # for this format -- the Kronecker product is already scaled as
        # trained. Only the user-facing weight slider scales it further.
        w1 = layer.w1.to(compute_dtype)
        w2 = layer.w2.to(compute_dtype)
        return torch.kron(w1, w2) * user_weight
    else:
        rank = layer.down.shape[0]
        scale = (layer.alpha / rank) if layer.alpha is not None else 1.0
        scale *= user_weight
        down = layer.down.to(compute_dtype)
        up = layer.up.to(compute_dtype)
        return (up @ down) * scale


def merge_layer_into_base(
    base_state: dict[str, torch.Tensor],
    layer: LoraLayer | LokrLayer,
    user_weight: float,
    compute_dtype: torch.dtype,
) -> None:
    base_w = base_state[layer.base_key]
    orig_dtype = base_w.dtype

    delta = _compute_delta(layer, user_weight, compute_dtype)

    # fp8-scaled checkpoints (e.g. Krea 2's *_fp8_scaled.safetensors) store a
    # companion "<key>_scale" tensor alongside each quantized weight. Adding a
    # LoRA delta directly to the raw fp8 values would silently corrupt them --
    # dequantize to full precision, merge, then requantize.
    is_fp8 = base_w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    scale_key = layer.base_key[: -len(".weight")] + ".weight_scale" if layer.base_key.endswith(".weight") else None
    has_scale = is_fp8 and scale_key is not None and scale_key in base_state

    if has_scale:
        weight_scale = base_state[scale_key].to(compute_dtype)
        dequantized = base_w.to(compute_dtype) * weight_scale
        merged = dequantized + delta.reshape(dequantized.shape)

        fp8_max = 448.0  # max representable magnitude of float8_e4m3fn
        max_abs = merged.abs().max()
        new_scale = (max_abs / fp8_max).clamp(min=1e-12)
        requantized = (merged / new_scale).clamp(-fp8_max, fp8_max).to(orig_dtype)

        base_state[layer.base_key] = requantized
        base_state[scale_key] = new_scale.reshape(base_state[scale_key].shape).to(base_state[scale_key].dtype)
    else:
        delta = delta.reshape(base_w.shape)
        merged = base_w.to(compute_dtype) + delta
        base_state[layer.base_key] = merged.to(orig_dtype)


def merge_lora_file(
    base_state: dict[str, torch.Tensor],
    lora_path: str,
    weight: float,
    compute_dtype: torch.dtype = torch.float32,
    progress_cb: Callable[[str], None] | None = None,
) -> MergeReport:
    """Merge a single LoRA file into base_state IN PLACE. Returns a report."""
    lora_state = load_state_dict(lora_path)
    pairs = extract_lora_pairs(lora_state)
    base_lookup, structural_index = build_base_lookup(base_state)

    matched, unmatched, shape_mismatches, structural_matched = match_layers(
        pairs, base_state, base_lookup, structural_index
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
        structural_matched=structural_matched,
    )


def check_compatibility(base_path: str, lora_path: str) -> MergeReport:
    """Dry-run: report how many LoRA layers would match, without merging."""
    base_state = load_state_dict(base_path)
    lora_state = load_state_dict(lora_path)
    pairs = extract_lora_pairs(lora_state)
    base_lookup, structural_index = build_base_lookup(base_state)
    matched, unmatched, shape_mismatches, structural_matched = match_layers(
        pairs, base_state, base_lookup, structural_index
    )
    return MergeReport(
        lora_file=Path(lora_path).name,
        matched=[l.base_key for l in matched],
        unmatched=unmatched,
        shape_mismatches=shape_mismatches,
        structural_matched=structural_matched,
    )


# --------------------------------------------------------------------------- #
# Save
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
# Multi-LoRA convenience wrapper (merge N LoRAs into one base in one go)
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
    """
    Load base once, merge every LoRA in `lora_specs` into it IN ORDER, then
    save one merged checkpoint. Each LoRA is merged with its own weight.

    Example (2 LoRA):
        reports = merge_multiple_loras(
            base_path="Krea2Turbo_Rekty_anjany.safetensors",
            lora_specs=[
                LoraSpec("detailer.safetensors", 0.7),
                LoraSpec("radiance.safetensors", 0.7),
            ],
            output_path="Krea2Turbo_Rekty_merged.safetensors",
        )
        for r in reports:
            print(r.lora_file, "matched:", len(r.matched), "unmatched:", len(r.unmatched))
    """
    base_state = load_state_dict(base_path)
    metadata = load_metadata(base_path)

    reports: list[MergeReport] = []
    for spec in lora_specs:
        if progress_cb:
            progress_cb(f"Merging {Path(spec.path).name} (weight={spec.weight}) ...")
        report = merge_lora_file(
            base_state=base_state,
            lora_path=spec.path,
            weight=spec.weight,
            compute_dtype=compute_dtype,
            progress_cb=progress_cb,
        )
        reports.append(report)
        if progress_cb:
            progress_cb(
                f"  -> {len(report.matched)} matched, "
                f"{len(report.unmatched)} unmatched, "
                f"{len(report.shape_mismatches)} shape mismatch"
            )

    save_merged(base_state, output_path, out_dtype=out_dtype, metadata=metadata)
    if progress_cb:
        progress_cb(f"Saved: {output_path}")

    return reports


# --------------------------------------------------------------------------- #
# CLI: merge N LoRAs into a base checkpoint from the command line
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Merge one or more LoRA files into a base checkpoint."
    )
    parser.add_argument("--base", required=True, help="Path to base checkpoint (.safetensors)")
    parser.add_argument("--output", required=True, help="Path for merged output (.safetensors)")
    parser.add_argument(
        "--lora",
        action="append",
        nargs=2,
        metavar=("PATH", "WEIGHT"),
        required=True,
        help="LoRA file + weight, e.g. --lora detailer.safetensors 0.7 (repeat for more LoRA)",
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
        print(f"{r.lora_file}: {len(r.matched)} matched "
              f"({len(r.structural_matched)} via structural guess), "
              f"{len(r.unmatched)} unmatched, {len(r.shape_mismatches)} shape mismatch")
        if r.structural_matched:
            print(f"  ⚠️ structural-guess (review before trusting): {r.structural_matched[:5]}")
        if r.unmatched:
            print(f"  contoh unmatched: {r.unmatched[:5]}")
        if r.shape_mismatches:
            print(f"  contoh shape mismatch: {r.shape_mismatches[:3]}")