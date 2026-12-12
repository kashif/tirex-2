"""Tests for drop-in BiFLA time mixers inside TiRex2."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_model

from tirex2 import TimeseriesType, load_model
from tirex2.model.tirex2 import TiRex2

_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA Triton kernels require CUDA/ROCm")


def _fla_tirex2_config(model_type: str, device: str = "cuda") -> dict:
    embedding_dim = 256
    patch_size = 16
    return {
        "stack_config": {
            "templates": {
                "fla_block": {
                    "time_mixer": {
                        "model_type": model_type,
                        "embedding_dim": embedding_dim,
                        "num_heads": 4,
                        "device": device,
                    },
                    "variate_mixer": {
                        "embedding_dim": embedding_dim,
                        "num_heads": 4,
                        "use_flex_attention": False,
                    },
                    "dropout": 0.0,
                    "eps": 1e-6,
                }
            },
            "recipe": ["fla_block", "fla_block"],
        },
        "num_blocks": 2,
        "embedding_dim": embedding_dim,
        "input_patch_size": patch_size,
        "output_patch_size": patch_size,
        "quantiles": [0.1, 0.5, 0.9],
        "tokenizer_cfg": {
            "output_patch_size": patch_size,
            "input_patch_size": patch_size,
            "input_patch_stride": patch_size,
        },
        "scaler_cfg": {"use_arcsinh": True, "binaryaware": True},
        "h_expand": 2,
        "context_len": 128,
        "future_len": 32,
        "input_ff_dim": 128,
        "act_func": "SiLU",
        "dropout": 0.0,
        "stack_out_norm_config": {"eps": 1e-6},
        "tta_diff": False,
        "device": device,
    }


@_needs_cuda
@pytest.mark.parametrize("model_type", ["bi-gla", "bi-kda", "bi-gdn", "bi-hgrn2"])
def test_bifla_forward_backward_and_native_forecast(tmp_path, model_type):
    cfg = _fla_tirex2_config(model_type, device="cuda")
    model = TiRex2(**cfg).cuda()

    # Multivariate + known-future covariate batch
    x = torch.randn(4, 160, device="cuda")
    x[:2, -32:] = float("nan")  # 2 targets with masked future; 2 known-future covariates
    batch = {
        "x": x,
        "group_vector": torch.zeros(4, dtype=torch.long, device="cuda"),
        "target_mask": torch.tensor([True, True, False, False], device="cuda"),
    }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(batch)
    assert out.shape == (4, 3, 160)
    assert torch.isfinite(out).all()
    out.float().pow(2).mean().backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"

    # Native safetensors round-trip + ForecastModel.forecast
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    save_model(model, str(tmp_path / "model.safetensors"))
    loaded = load_model(tmp_path, device="cuda", cuda_graphs=False)
    ts = TimeseriesType(
        target=torch.randn(2, 128),
        past_covariates=torch.randn(1, 128),
        future_covariates=torch.randn(2, 160),
    )
    fc = loaded.forecast([ts], prediction_length=32, output_type="torch")[0]
    assert fc.shape == (2, 3, 32)
    assert torch.isfinite(fc).all()
