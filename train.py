import torch
import torch.distributed as dist

import os
import time

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from collate import collate_fn
from util import (
    make_deterministic_noise_time,
    seed_rng,
    build_delta_timestamps,
    patch_smolvla_attention,
    MfuTracker,
)


from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

# training meta
model_id = "/dataset_rc/smolvla/smolvla_libero"

BASE_SEED = 1234


def _as_bool(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


DETERMINISTIC_TRAINING = _as_bool("DETERMINISTIC_TRAINING", False)
TWO_SAMPLE_DEBUG = _as_bool("TWO_SAMPLE_DEBUG", False)
USE_SDPA_ATTN = _as_bool("USE_SDPA_ATTN", True)
USE_AMP = _as_bool("USE_AMP", False)

# training config
num_epochs = 1
num_iters = 1000
batch_size = int(os.environ.get("BATCH_SIZE", "1"))


def main():
    print(
        f"DETERMINISTIC_TRAINING: {DETERMINISTIC_TRAINING}, TWO_SAMPLE_DEBUG: {TWO_SAMPLE_DEBUG}, BATCH_SIZE: {batch_size}"
    )

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()

    seed_rng(BASE_SEED)

    raw_policy = SmolVLAPolicy.from_pretrained(model_id).to(device).train()
    patch_smolvla_attention(raw_policy, use_sdpa=USE_SDPA_ATTN)
    policy = DDP(raw_policy, device_ids=[local_rank])
    preprocess, _ = make_pre_post_processors(
        raw_policy.config,
        model_id,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    train_dataset = LeRobotDataset(
        "/dataset_rc/smolvla/libero/libero",
        delta_timestamps=build_delta_timestamps(
            raw_policy.config
        ),  # NOTE(liuw50) used to unblock bs = 64 training
    )
    if TWO_SAMPLE_DEBUG:
        train_dataset = train_dataset[:2]

    train_sampler = DistributedSampler(
        train_dataset, shuffle=False
    )  # NOTE(liuw50) for deterministic training and testing purpose
    dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=batch_size,
        num_workers=32,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)

    mfu = MfuTracker()

    for epoch in range(num_epochs):
        last_iter_timestamp = time.time()
        last_data_timestamp = time.time()
        for iter, data in enumerate(dataloader):
            data_time = time.time() - last_data_timestamp
            batch = dict(data)
            batch = preprocess(batch)

            optimizer.zero_grad()

            # NOTE(liuw50) Used to ensure bs = 1 + gpu = 1's reproducibility, legacy change
            seed_rng(BASE_SEED + epoch * 1000_000 + iter)

            def fwd_bwd():
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=USE_AMP
                ):
                    if DETERMINISTIC_TRAINING:
                        horizon = batch["action"].shape[1]
                        noise, timesteps = make_deterministic_noise_time(
                            batch["index"],
                            horizon,
                            raw_policy.config.max_action_dim,
                            device,
                        )
                        loss, _ = policy.forward(batch, noise=noise, time=timesteps)
                    else:
                        loss, _ = policy.forward(batch)
                loss.backward()
                return loss

            loss = mfu.measure_per_iter_flops(fwd_bwd)
            loss_for_log = loss.detach()
            if world_size > 1:
                dist.all_reduce(loss_for_log, op=dist.ReduceOp.AVG)

            optimizer.step()

            current_time = time.time() - last_iter_timestamp
            last_iter_timestamp = time.time()
            mfu.update(current_time)
            allocated_bytes = torch.cuda.max_memory_allocated(device)
            items_per_seconds = 1 / current_time * batch_size * world_size
            last_data_timestamp = time.time()

            if dist.get_rank() == 0:
                print(
                    f"Epoch: {epoch}, iter: {iter}, Loss: {loss_for_log}, iter_time: {current_time:.3f}, "
                    f"memory: {allocated_bytes / 1024**3:.2f} GB, consumed items: {items_per_seconds:.3f}, "
                    f"data time: {data_time:.3f}, mfu: {mfu.mfu * 100:.1f}%"
                )

            if iter == num_iters - 1:
                break

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
