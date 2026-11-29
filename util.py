import torch

NOISE_SEED = 0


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
