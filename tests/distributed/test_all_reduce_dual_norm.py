# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The one-shot all-reduce fused into a gated residual and the next RMSNorm
matches all-reducing in FP32 and then applying both norms."""

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_tensor_model_parallel_rank,
)
from vllm.platforms import current_platform

from ..utils import multi_gpu_test
from .eplb_utils import distributed_run, set_env_vars_and_device

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="NVLink multicast collective for SM100",
)

_HIDDEN = 8192
_EPS = 1e-5


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS)


def all_reduce_dual_norm_matches(
    env: dict[str, str], world_size: int, fp32_weights: bool
) -> None:
    set_env_vars_and_device(env)
    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(world_size, 1)
    from vllm.models.common.ops.all_reduce_dual_norm import DualNormConstants
    from vllm.models.common.ops.mnnvl_fusions import (
        maybe_create_all_reduce_dual_norm,
    )

    op = maybe_create_all_reduce_dual_norm(_HIDDEN, 48)
    if op is None:
        pytest.skip("NVLink multicast is unavailable")
    assert op is not None
    constants = DualNormConstants(
        post_eps=_EPS,
        next_eps=_EPS,
        post_gain_center=0.0,
        next_gain_center=0.0,
        has_post_weight=False,
        has_router=False,
        fp32_weights=fp32_weights,
    )
    rank = get_tensor_model_parallel_rank()
    weight_dtype = torch.float32 if fp32_weights else torch.bfloat16
    generator = torch.Generator("cuda").manual_seed(0)

    def randn(*shape: int, dtype=torch.float32) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, device="cuda").to(dtype)

    # Ergo's gated residual: the post-norm weight folds into the branch scale.
    alpha, branch_coefficient, post_weight = (
        randn(_HIDDEN),
        randn(_HIDDEN),
        randn(_HIDDEN),
    )
    beta = branch_coefficient * post_weight
    next_weight = randn(_HIDDEN, dtype=weight_dtype)
    # Consecutive calls of different sizes cycle the mailbox stages.
    for num_tokens in (1, 48, 7):
        residual = randn(num_tokens, _HIDDEN)
        partials = [
            randn(num_tokens, _HIDDEN, dtype=torch.bfloat16) for _ in range(world_size)
        ]
        norm_output, residual_output = op(
            partials[rank],
            residual,
            alpha,
            beta,
            next_weight,
            constants=constants,
            post_weight=None,
            router_output=None,
        )
        branch = sum(p.float() for p in partials)
        expected = (
            branch_coefficient * _rms_norm(branch) * post_weight + alpha * residual
        )
        torch.testing.assert_close(residual_output, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            norm_output,
            (_rms_norm(expected) * next_weight.float()).bfloat16(),
            rtol=2**-7,
            atol=1e-6,
        )


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("fp32_weights", [False, True])
def test_all_reduce_dual_norm(fp32_weights: bool) -> None:
    distributed_run(all_reduce_dual_norm_matches, 2, fp32_weights)
