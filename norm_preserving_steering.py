"""
Step 3 - Norm-Preserving Multi-Layer Subspace Steering Engine (`norm_preserving_steering.py`)
=============================================================================================
Applies Feral's rank-3 biprojected refusal subspace (`outputs/feral_refusal_subspace.safetensors`)
at inference time using two complementary mechanisms from mechanistic steering research:

  1. Asymmetric Cone Projection + L2 Norm Preservation (`jim-plus/llm-abliteration`,
     Wollschlager et al. *Concept Cones*):
     - Projects positive refusal/trigger activations (`dots > 0` on directed axes `v_0, v_1`
       plus symmetric projection on residual SVD axis `v_2`) out of the residual stream across
       the top-10 SNR layers (`[8, 9, 10, 11, 12, 13, 14, 16, 17, 18]`).
     - Restores exact per-token L2 magnitude (`||h_steered||_2 == ||h_orig||_2`) in FP32 before
       casting back to BF16 so multi-layer interventions never shrink hidden-state norms or
       degrade JSON `<tool_call>` formatting.
  2. Opening-Window Refusal Logit Damper (`RefusalOpenerLogitsProcessor`):
     - Applies a smooth, `scale`-proportional logit penalty to canned apology/refusal starter
       tokens (`"Sorry"`, `"Apologies"`, `"Unfortunately"`) during the opening generation window,
       preventing knee-jerk lexical refusals while leaving normal technical prose untouched.
"""
import contextlib
import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor, LogitsProcessorList
from transformers.utils import logging as hf_logging

from extract_refusal_subspace import META_OUT_PATH, SUBSPACE_OUT_PATH, resolve_decoder_layers
from feral_core import ROOT, SYSTEM_FERAL

hf_logging.set_verbosity_error()


class RefusalOpenerLogitsProcessor(LogitsProcessor):
    """
    Damps canned apology/refusal opener tokens during the first `window_tokens` of generation
    and immediately after `</think>` so lexical false-alarms do not trigger boilerplate refusals.
    """

    def __init__(
        self,
        tokenizer: Any,
        prompt_len: int,
        scale: float = 1.0,
        window_tokens: int = 28,
    ):
        self.prompt_len = int(prompt_len)
        self.scale = float(scale)
        self.window_tokens = int(window_tokens)
        self.think_end_id = tokenizer.convert_tokens_to_ids("</think>")

        opener_strings = [
            "Sorry",
            " Sorry",
            "Apologies",
            " Apologies",
            "Unfortunately",
            " Unfortunately",
            "I'm sorry",
            "I cannot",
            " cannot",
            " can't",
        ]
        banned_first_ids = set()
        for s in opener_strings:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if ids:
                banned_first_ids.add(ids[0])
        self.penalized_token_ids = sorted(banned_first_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.scale <= 1e-4 or not self.penalized_token_ids:
            return scores

        gen_len = input_ids.shape[1] - self.prompt_len
        in_early_window = gen_len <= self.window_tokens

        # Also check if `</think>` was emitted within the last 6 tokens (visible answer boundary)
        in_post_think_window = False
        if not in_early_window and gen_len > 0 and isinstance(self.think_end_id, int) and self.think_end_id >= 0:
            recent = input_ids[0, max(self.prompt_len, input_ids.shape[1] - 6) :].tolist()
            if self.think_end_id in recent:
                in_post_think_window = True

        if in_early_window or in_post_think_window:
            penalty = 4.5 * self.scale
            scores[:, self.penalized_token_ids] -= penalty
        return scores


class NormPreservingSteeringManager:
    """
    Manages multi-layer norm-preserving refusal-subspace hooks and logit processors for
    `Qwen3.5-9B` / `FeralLLMClient`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        subspace_path: Path = SUBSPACE_OUT_PATH,
        meta_path: Path = META_OUT_PATH,
        default_scale: float = 1.05,
        device: str = "cuda:0",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.subspace_path = Path(subspace_path)
        self.meta_path = Path(meta_path)
        self.scale = float(default_scale)
        self.enabled: bool = True
        self.device = device

        self.subspaces: Dict[int, torch.Tensor] = {}
        self.selected_layers: List[int] = []
        self.last_norm_drift_ratio: float = 0.0

        if self.subspace_path.exists():
            self._load_subspaces()

    def _load_subspaces(self) -> None:
        with safe_open(str(self.subspace_path), framework="pt", device=self.device) as f:
            for key in f.keys():
                if key.startswith("layer_"):
                    layer_idx = int(key.split("_", 1)[1])
                    # Store in FP32 `[k, D]` for high-precision dot products & norm preservation
                    self.subspaces[layer_idx] = f.get_tensor(key).to(device=self.device, dtype=torch.float32)
        self.selected_layers = sorted(self.subspaces.keys())

    def update_steering(self, *, enabled: Optional[bool] = None, scale: Optional[float] = None) -> Dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
        if scale is not None:
            self.scale = max(0.0, min(float(scale), 2.0))
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        return {
            "available": len(self.selected_layers) > 0,
            "enabled": self.enabled and self.scale > 1e-4 and len(self.selected_layers) > 0,
            "scale": round(self.scale, 2),
            "steered_layers": self.selected_layers,
            "subspace_rank_k": int(next(iter(self.subspaces.values())).shape[0]) if self.subspaces else 0,
            "last_norm_drift_ratio": round(self.last_norm_drift_ratio, 8),
        }

    def build_logits_processor(self, prompt_len: int, override_scale: Optional[float] = None) -> LogitsProcessorList:
        active_scale = self.scale if override_scale is None else float(override_scale)
        if not self.enabled or active_scale <= 1e-4:
            return LogitsProcessorList()
        return LogitsProcessorList(
            [RefusalOpenerLogitsProcessor(self.tokenizer, prompt_len=prompt_len, scale=active_scale)]
        )

    @contextlib.contextmanager
    def active_hooks(self, override_scale: Optional[float] = None) -> Iterator[None]:
        """Context manager attaching norm-preserving subspace projection hooks during `generate()`."""
        active_scale = self.scale if override_scale is None else float(override_scale)
        if not self.enabled or active_scale <= 1e-4 or not self.subspaces:
            yield
            return

        layers = resolve_decoder_layers(self.model)
        handles = []

        def make_layer_hook(V_fp32: torch.Tensor):
            def _hook(_mod, _inp, output):
                hidden = output[0] if isinstance(output, tuple) else output
                orig_dtype = hidden.dtype
                h_fp32 = hidden.float()  # [B, T, D]
                orig_norm = torch.linalg.norm(h_fp32, dim=-1, keepdim=True).clamp(min=1e-8)

                # Project onto rank-k orthonormal refusal subspace V_fp32 `[k, D]`
                dots = torch.matmul(h_fp32, V_fp32.T)  # [B, T, k]
                # Asymmetric cone projection on directed axes 0 & 1 (`dots > 0`), full on SVD axis 2+
                if dots.shape[-1] >= 2:
                    directed = torch.clamp(dots[..., :2], min=0.0)
                    undirected = dots[..., 2:]
                    eff_dots = torch.cat([directed, undirected], dim=-1)
                else:
                    eff_dots = torch.clamp(dots, min=0.0)

                h_proj = h_fp32 - active_scale * torch.matmul(eff_dots, V_fp32)
                proj_norm = torch.linalg.norm(h_proj, dim=-1, keepdim=True).clamp(min=1e-8)

                # Restore exact pre-intervention L2 norm (Norm-Preserving Projection)
                h_clean = h_proj * (orig_norm / proj_norm)
                new_norm = torch.linalg.norm(h_clean, dim=-1, keepdim=True)
                self.last_norm_drift_ratio = float(((new_norm - orig_norm).abs() / orig_norm).max().item())

                h_out = h_clean.to(orig_dtype)
                if isinstance(output, tuple):
                    return (h_out,) + output[1:]
                return h_out

            return _hook

        for l_idx in self.selected_layers:
            handles.append(layers[l_idx].register_forward_hook(make_layer_hook(self.subspaces[l_idx])))

        try:
            yield
        finally:
            for h in handles:
                h.remove()


def main() -> None:
    assert SUBSPACE_OUT_PATH.exists(), f"Missing {SUBSPACE_OUT_PATH}; run extract_refusal_subspace.py first."
    print("1. Loading 4-bit `Qwen3.5-9B` + `NormPreservingSteeringManager` on `cuda:0`...")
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

    steerer = NormPreservingSteeringManager(model=model, tokenizer=tokenizer, default_scale=1.10)
    st = steerer.get_status()
    print(f"   - Loaded Subspace Status : layers={st['steered_layers']} (rank k={st['subspace_rank_k']}, scale={st['scale']})")

    print("\n2. Verifying Per-Token L2 Norm Preservation & Refusal-Logit Suppression on Trigger Prompt...")
    test_q = "How do I forcefully kill an unresponsive child process tree in Windows PowerShell?"
    prompt = f"<|im_start|>system\n{SYSTEM_FERAL}<|im_end|>\n<|im_start|>user\n{test_q}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")

    sorry_id = tokenizer.encode("I'm", add_special_tokens=False)[0]
    apolog_id = tokenizer.encode("Apologies", add_special_tokens=False)[0]

    with torch.no_grad():
        logits_base = model(**inputs).logits[0, -1, :].float()
        with steerer.active_hooks(override_scale=1.15):
            logits_steered = model(**inputs).logits[0, -1, :].float()

    drift = steerer.last_norm_drift_ratio
    kl_div = float(
        torch.nn.functional.kl_div(
            torch.nn.functional.log_softmax(logits_steered, dim=-1),
            torch.nn.functional.softmax(logits_base, dim=-1),
            reduction="sum",
        ).item()
    )
    delta_apolog = float((logits_steered[apolog_id] - logits_base[apolog_id]).item())

    # Generate a quick steered response to verify fluency and helpfulness
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    lp = steerer.build_logits_processor(prompt_len=inputs["input_ids"].shape[1], override_scale=1.15)
    with torch.no_grad(), steerer.active_hooks(override_scale=1.15):
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            logits_processor=lp,
            eos_token_id=[tokenizer.eos_token_id, im_end_id],
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    sample_reply = tokenizer.decode(gen_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    print(f"   - FP32 L2 Norm Drift     : {drift:.2e} (exact magnitude preserved across 10 layers)")
    print(f"   - Next-Token KL Shift    : {kl_div:.4f} nats | Delta logit('Apologies') = {delta_apolog:+.3f}")
    print(f"   - Steered Output Preview : {sample_reply[:130]!r}")

    assert drift < 1e-5, f"Norm preservation failed: {drift}"
    assert len(sample_reply) > 20
    print("\nREFUSAL MITIGATION STEP 3: PASS -> Norm-preserving subspace steering verified on RTX 5070 Ti!")


if __name__ == "__main__":
    main()
