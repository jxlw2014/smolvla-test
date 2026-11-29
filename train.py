import torch
import torch.distributed as dist

import os
import time

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

BASE_SEED = 1234


def seed_rng(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

# training meta
model_id = "/dataset_rc/smolvla/smolvla_libero"

num_epochs = 1
num_iters = 100
batch_size = 1

assert batch_size == 1, "Only support bs = 1 now"


def main():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()

    seed_rng(BASE_SEED)

    raw_policy = SmolVLAPolicy.from_pretrained(model_id).to(device).train()
    policy = DDP(raw_policy, device_ids=[local_rank])
    preprocess, _ = make_pre_post_processors(
        raw_policy.config,
        model_id,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    # load a lerobotdataset
    train_dataset = LeRobotDataset("/dataset_rc/smolvla/libero/libero")
    train_sampler = DistributedSampler(
        train_dataset, shuffle=False
    )  # NOTE(liuw50) for deterministic training and testing purpose
    dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=batch_size,
        num_workers=8,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)

    for epoch in range(num_epochs):
        last_iter_timestamp = time.time()
        last_data_timestamp = time.time()
        for iter, data in enumerate(dataloader):
            data_time = time.time() - last_data_timestamp
            batch = dict(data)
            batch = preprocess(batch)

            optimizer.zero_grad()

            # NOTE(liuw50) for deterministic training
            seed_rng(BASE_SEED + epoch * 1000_000 + iter)

            loss, outputs = policy.forward(batch)
            loss.backward()
            optimizer.step()

            current_time = time.time() - last_iter_timestamp
            last_iter_timestamp = time.time()
            allocated_bytes = torch.cuda.max_memory_allocated(device)
            items_per_seconds = 1 / current_time * batch_size * world_size
            last_data_timestamp = time.time()

            if dist.get_rank() == 0:
                print(
                    f"Epoch: {epoch}, iter: {iter}, Loss: {loss}, iter_time: {current_time:.3f}, "
                    f"memory: {allocated_bytes / 1024**3:.2f} GB, items: {items_per_seconds:.3f}, "
                    f"data time: {data_time:.3f}"
                )

            if iter == num_iters - 1:
                break

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
