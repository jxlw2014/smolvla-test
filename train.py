import torch
import time

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

# training meta
num_epochs = 10
batch_size = 1

# load a policy
model_id = "/dataset_rc/smolvla/smolvla_libero"
device = torch.device("cuda:0")

policy = SmolVLAPolicy.from_pretrained(model_id).to(device).train()

preprocess, postprocess = make_pre_post_processors(
    policy.config,
    model_id,
    preprocessor_overrides={"device_processor": {"device": str(device)}},
)
# load a lerobotdataset
dataset = LeRobotDataset("/dataset_rc/smolvla/libero/libero")

optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)

for epoch in range(num_epochs):
    # Single bs training
    last_iter_timestamp = time.time()
    for iter, data in enumerate(dataset):
        batch = dict(data)
        batch = preprocess(batch)

        optimizer.zero_grad()
        loss, outputs = policy.forward(batch)
        loss.backward()
        optimizer.step()

        current_time = time.time() - last_iter_timestamp
        last_iter_timestamp = time.time()
        allocated_bytes = torch.cuda.max_memory_allocated(device)
        items_per_seconds = 1 / current_time * batch_size

        print(
            f"Epoch: {epoch}, iter: {iter}, Loss: {loss}, iter_time: {current_time:.3f}, "
            f"memory: {allocated_bytes / 1024**3:.2f} GB, items: {items_per_seconds:.3f}"
        )
