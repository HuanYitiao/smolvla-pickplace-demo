import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

print("=== Step 1: Load dataset ===")
dataset = LeRobotDataset("lerobot/svla_so101_pickplace")
print(f"Episodes: {dataset.num_episodes}")
print(f"Frames: {dataset.num_frames}")
print(f"Features: {list(dataset.features.keys())}")

print("\n=== Step 2: Load model ===")
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
policy = policy.to("cuda")
policy.eval()
print(f"Parameters: {sum(p.numel() for p in policy.parameters()) / 1e6:.1f}M")
print("Done!")
