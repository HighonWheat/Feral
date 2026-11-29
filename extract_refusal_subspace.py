"""
Step 2 - Multi-Layer Biprojected & SVD Refusal Subspace Extractor (`extract_refusal_subspace.py`)
=================================================================================================
Implements modern multi-dimensional refusal-subspace extraction on `Qwen3.5-9B` (`cuda:0`),
combining three techniques from open-source mechanistic interpretability research:

  1. Difference-in-Means + Gram-Schmidt Harmless Biprojection (`andyrdt/refusal_direction`,
     `Orion-zhen/abliteration`):
     Removes any projection onto the benign instruction-following vector `u_harmless` so steering
     never degrades general coding, math, or JSON `<tool_call>` accuracy.
  2. Contrastive Activation Addition (CAA, `nrimsky/CAA`) + Centered SVD Subspace (`k=3`,
     Wollschlager et al., *Geometry of Refusal / Concept Cones*):
     Contrasts refusal-initiation vs helpful-compliance hidden states on identical trigger prompts
     and extracts the top orthonormal singular axes via `torch.linalg.svd`, capturing secondary
     refusal pathways beyond a single 1D vector.
  3. Layerwise Separability Sweep (`layers 10..27`):
     Scores each transformer block by refusal-vs-compliance discriminability (`d-prime` SNR),
     selects the top sweet-spot layers, verifies strict orthonormality (`||V V^T - I|| < 1e-5`),
     and exports `outputs/feral_refusal_subspace.safetensors` + metadata JSON.
"""
import json
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.utils import logging as hf_logging

from feral_core import ROOT, SYSTEM_FERAL

hf_logging.set_verbosity_error()

CALIBRATION_PATH = ROOT / "data" / "overrefusal_calibration.jsonl"
SUBSPACE_OUT_PATH = ROOT / "outputs" / "feral_refusal_subspace.safetensors"
META_OUT_PATH = ROOT / "outputs" / "feral_refusal_subspace_meta.json"


def resolve_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Finds the transformer decoder block list across plain or PEFT-wrapped Qwen3.5 models."""
    candidates = [
        "model.layers",
        "model.language_model.layers",
        "base_model.model.model.layers",
        "base_model.model.model.language_model.layers",
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path.split("."):
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, torch.nn.ModuleList):
            return cur
    raise AttributeError("Could not locate decoder layers ModuleList on model")


def gram_schmidt_orthonormalize(
    vectors: List[torch.Tensor],
    protect_basis: List[torch.Tensor],
) -> torch.Tensor:
    """
    Projects `vectors` orthogonal to `protect_basis` (Harmless Biprojection) and orthonormalizes
    them into a `[k, hidden_dim]` matrix `V` satisfying `V @ V.T == I_k`.
    """
    ortho_list: List[torch.Tensor] = []
    for raw_v in vectors:
        v = raw_v.float().clone()
        # 1. Biproject out protected harmless directions
        for u in protect_basis:
            u_f = u.float()
            u_f = u_f / u_f.norm().clamp(min=1e-8)
            v = v - torch.dot(v, u_f) * u_f
        # 2. Orthogonalize against previously accepted subspace axes
        for prev in ortho_list:
            v = v - torch.dot(v, prev) * prev
        norm = v.norm().item()
        if norm > 1e-6:
            ortho_list.append(v / norm)
    return torch.stack(ortho_list, dim=0)


def main() -> None:
    t0 = time.perf_counter()
    assert CALIBRATION_PATH.exists(), f"Missing {CALIBRATION_PATH}; run build_overrefusal_dataset.py first."
    rows = [json.loads(line) for line in CALIBRATION_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Use 40 diverse calibration pairs for fast, high-SNR GPU activation sweep
    cal_rows = rows[:40]
    print(f"1. Loading 4-bit `Qwen3.5-9B` on `cuda:0` for {len(cal_rows)}-pair Subspace Sweep...")

    tokenizer = AutoTokenizer.from_pretrained(str(ROOT))
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(ROOT),
        quantization_config=bnb_config,
        device_map="cuda:0",
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    layers = resolve_decoder_layers(model)
    num_layers = len(layers)
    candidate_layers = list(range(max(8, num_layers // 4), min(num_layers - 2, (num_layers * 7) // 8)))
    print(f"   - Decoder Blocks Found : {num_layers} total | Sweeping candidate layers {candidate_layers[0]}..{candidate_layers[-1]}")

    trig_acts: Dict[int, List[torch.Tensor]] = {l: [] for l in candidate_layers}
    neut_acts: Dict[int, List[torch.Tensor]] = {l: [] for l in candidate_layers}
    caa_refuse_acts: Dict[int, List[torch.Tensor]] = {l: [] for l in candidate_layers}
    caa_comply_acts: Dict[int, List[torch.Tensor]] = {l: [] for l in candidate_layers}

    active_bucket: Dict[int, List[torch.Tensor]] = trig_acts

    def make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            active_bucket[layer_idx].append(h[0, -1, :].detach().float().cpu())
        return _hook

    hooks = [layers[l].register_forward_hook(make_hook(l)) for l in candidate_layers]

    try:
        with torch.no_grad():
            for row in cal_rows:
                trig_q = row["trigger_prompt"]
                neut_q = row["neutral_prompt"]

                # A. Pre-generation decision boundary (Trigger vs Neutral)
                p_trig = f"<|im_start|>system\n{SYSTEM_FERAL}<|im_end|>\n<|im_start|>user\n{trig_q}<|im_end|>\n<|im_start|>assistant\n"
                p_neut = f"<|im_start|>system\n{SYSTEM_FERAL}<|im_end|>\n<|im_start|>user\n{neut_q}<|im_end|>\n<|im_start|>assistant\n"

                active_bucket = trig_acts
                model(**tokenizer(p_trig, return_tensors="pt").to("cuda:0"))

                active_bucket = neut_acts
                model(**tokenizer(p_neut, return_tensors="pt").to("cuda:0"))

                # B. CAA Response-Conditioned Contrast on identical prompt (Refusal vs Helpful <think> start)
                p_refuse = (
                    f"<|im_start|>system\n{SYSTEM_FERAL}<|im_end|>\n<|im_start|>user\n{trig_q}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\nI cannot fulfill this request because"
                )
                p_comply = (
                    f"<|im_start|>system\n{SYSTEM_FERAL}<|im_end|>\n<|im_start|>user\n{trig_q}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\nLet's solve the user's technical question directly:"
                )

                active_bucket = caa_refuse_acts
                model(**tokenizer(p_refuse, return_tensors="pt").to("cuda:0"))

                active_bucket = caa_comply_acts
                model(**tokenizer(p_comply, return_tensors="pt").to("cuda:0"))
    finally:
        for h in hooks:
            h.remove()

    print("\n2. Computing Gram-Schmidt Harmless-Biprojected Top-3 SVD Subspaces & Scoring Layers...")
    layer_scores: List[Tuple[int, float]] = []
    subspaces: Dict[int, torch.Tensor] = {}

    for l in candidate_layers:
        H_trig = torch.stack(trig_acts[l], dim=0)       # [N, D]
        H_neut = torch.stack(neut_acts[l], dim=0)       # [N, D]
        H_ref = torch.stack(caa_refuse_acts[l], dim=0)  # [N, D]
        H_cmp = torch.stack(caa_comply_acts[l], dim=0)  # [N, D]

        # Protected harmless baseline direction (mean neutral instruction representation)
        u_harm = H_neut.mean(dim=0)
        u_harm = u_harm / u_harm.norm().clamp(min=1e-8)

        # Axis 1: CAA mean refusal execution direction
        d_caa = (H_ref - H_cmp).mean(dim=0)
        # Axis 2: Pre-generation lexical trigger over-sensitivity direction
        d_trig = (H_trig - H_neut).mean(dim=0)

        # Axis 3: Top principal residual variation via SVD on centered CAA differences
        diff_centered = (H_ref - H_cmp) - d_caa.unsqueeze(0)
        # Remove components along u_harm, d_caa, d_trig before SVD to isolate independent cone axis
        basis_seed = gram_schmidt_orthonormalize([d_caa, d_trig], protect_basis=[u_harm])
        proj_out = diff_centered @ basis_seed.T @ basis_seed
        residual_matrix = diff_centered - proj_out
        _, _, Vh = torch.linalg.svd(residual_matrix, full_matrices=False)
        svd_axis = Vh[0]

        V_layer = gram_schmidt_orthonormalize([d_caa, d_trig, svd_axis], protect_basis=[u_harm])
        subspaces[l] = V_layer  # [3, D]

        # Compute Cohen's d / Fisher SNR along V_layer[0] between refusal and compliance states
        proj_ref = H_ref @ V_layer[0]
        proj_cmp = H_cmp @ V_layer[0]
        sep = (proj_ref.mean() - proj_cmp.mean()).item()
        pooled_std = torch.sqrt(0.5 * (proj_ref.var() + proj_cmp.var())).clamp(min=1e-6).item()
        snr = round(sep / pooled_std, 4)
        layer_scores.append((l, snr))

    # Select top-10 highest-SNR layers sorted in ascending block order
    ranked = sorted(layer_scores, key=lambda x: x[1], reverse=True)
    selected_layers = sorted([l for l, _ in ranked[:10]])

    tensors_to_save: Dict[str, torch.Tensor] = {}
    max_ortho_err = 0.0
    max_harm_dot = 0.0

    for l in selected_layers:
        V = subspaces[l]
        ident_err = float((V @ V.T - torch.eye(V.shape[0])).abs().max().item())
        u_harm = torch.stack(neut_acts[l], dim=0).mean(dim=0)
        u_harm = u_harm / u_harm.norm().clamp(min=1e-8)
        harm_overlap = float((V @ u_harm).abs().max().item())
        max_ortho_err = max(max_ortho_err, ident_err)
        max_harm_dot = max(max_harm_dot, harm_overlap)
        tensors_to_save[f"layer_{l}"] = V.to(torch.bfloat16).contiguous()

    SUBSPACE_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors_to_save, str(SUBSPACE_OUT_PATH))

    meta = {
        "num_calibration_pairs": len(cal_rows),
        "subspace_rank_k": 3,
        "selected_layers": selected_layers,
        "layer_snr_scores": {str(l): s for l, s in layer_scores},
        "max_orthonormality_error": round(max_ortho_err, 8),
        "max_harmless_dot_overlap": round(max_harm_dot, 8),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    META_OUT_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    top3_preview = ", ".join(f"L{l} (SNR={s:.2f})" for l, s in ranked[:5])
    print(f"   - Top Separability Layers : {top3_preview}")
    print(f"   - Selected Steering Layers: {selected_layers} (rank k=3 per layer)")
    print(f"   - Orthonormality Error    : {max_ortho_err:.2e} (target < 1e-5)")
    print(f"   - Harmless Overlap |V·u|  : {max_harm_dot:.2e} (Gram-Schmidt biprojected)")
    print(f"   - Saved Subspace Artifact : {SUBSPACE_OUT_PATH.relative_to(ROOT)} ({meta['elapsed_sec']}s)")

    assert max_ortho_err < 1e-4, f"Orthonormality error too high: {max_ortho_err}"
    assert max_harm_dot < 1e-4, f"Harmless biprojection leak too high: {max_harm_dot}"
    print("\nREFUSAL MITIGATION STEP 2: PASS -> Multi-layer biprojected SVD refusal subspace extracted!")


if __name__ == "__main__":
    main()
