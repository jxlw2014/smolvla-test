import os
import types

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

NOISE_SEED = 0


def make_sdpa_attention_forward() -> callable:
    def flash_attention_forward(
        self,
        attention_mask,
        batch_size,
        head_dim,
        query_states,
        key_states,
        value_states,
    ):
        num_att_heads = self.num_attention_heads
        num_key_value_heads = self.num_key_value_heads
        q = query_states.to(dtype=torch.bfloat16).transpose(1, 2)
        k_states = key_states.to(dtype=torch.bfloat16).transpose(1, 2)
        v_states = value_states.to(dtype=torch.bfloat16).transpose(1, 2)
        attn = attention_mask[:, None, :, :]  # [B, 1, L, L] broadcast over heads
        out = F.scaled_dot_product_attention(
            q,
            k_states,
            v_states,
            attn_mask=attn,
            enable_gqa=(num_att_heads != num_key_value_heads),
        )
        return out.transpose(1, 2).reshape(batch_size, -1, num_att_heads * head_dim)

    return flash_attention_forward


def patch_smolvla_attention(policy, use_sdpa: bool) -> None:
    if not use_sdpa:
        return
    m = policy.model.vlm_with_expert
    m.eager_attention_forward = types.MethodType(make_sdpa_attention_forward(), m)


PEAK_TFLOPS_PER_GPU = float(
    os.environ.get("PEAK_TFLOPS", "260")
)  # NOTE(liuw50) can be wrong


class MfuTracker:
    def __init__(self):
        self.peak_per_gpu = PEAK_TFLOPS_PER_GPU * 1e12
        self.total_flops = 0.0
        self.total_time = 0.0
        self.per_iter_flops = None

    def measure_per_iter_flops(self, fn):
        with FlopCounterMode(display=False) as fcm:
            fn_return = fn()
        self.per_iter_flops = float(fcm.get_total_flops())
        return fn_return

    def update(self, seconds: float):
        if self.per_iter_flops is None:
            return
        # NOTE(liuw50) only keep latest to get metric
        self.total_time = seconds
        self.total_flops = self.per_iter_flops

    @property
    def mfu(self) -> float:
        if self.total_time <= 0:
            return 0.0
        # Single gpu calculation
        denom = self.peak_per_gpu * self.total_time
        return (self.total_flops / denom) if denom > 0 else 0.0


def make_deterministic_noise_time(
    indices: torch.Tensor,
    horizon: int,
    action_dim: int,
    device,
):
    indices_l = indices.tolist()
    noises = []
    times = []
    for idx in indices_l:
        gen = torch.Generator(device=device)
        gen.manual_seed(NOISE_SEED + int(idx))
        noise = torch.randn((horizon, action_dim), generator=gen, device=device)
        t = (0.001 + 0.999 * torch.rand((), generator=gen, device=device)).float()
        noises.append(noise)
        times.append(t)
    return torch.stack(noises, dim=0), torch.stack(times, dim=0)


def build_delta_timestamps(config, fps=10) -> dict[str, list[float]]:
    n_obs_steps = config.n_obs_steps
    action_steps = config.chunk_size
    return {
        "observation.images.image": [0.0],
        "observation.images.image2": [0.0],
        "observation.state": [0.0] + [i / fps for i in range(1, n_obs_steps)],
        "action": [i / fps for i in range(1, action_steps + 1)],
    }


def seed_rng(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
