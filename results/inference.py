import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import matplotlib.pyplot as plt
import numpy as np

model_id = "lerobot/smolvla_base"
device = torch.device("cuda")

print("=== Loading model ===")
policy = SmolVLAPolicy.from_pretrained(model_id).to(device).eval()

# Remap input_features: camera1->up, camera2->side, remove camera3
print(f"Original image features: {list(policy.config.image_features.keys())}")

cam1_feat = policy.config.input_features.pop("observation.images.camera1")
cam2_feat = policy.config.input_features.pop("observation.images.camera2")
policy.config.input_features.pop("observation.images.camera3", None)

policy.config.input_features["observation.images.up"] = cam1_feat
policy.config.input_features["observation.images.side"] = cam2_feat
print(f"Remapped image features: {list(policy.config.image_features.keys())}")

print("=== Loading preprocessors ===")
preprocess, postprocess = make_pre_post_processors(
    policy.config, model_id,
    preprocessor_overrides={"device_processor": {"device": str(device)}},
)

print("=== Loading dataset ===")
dataset = LeRobotDataset("lerobot/svla_so101_pickplace")

frame = dict(dataset[0])
print(f"Task: {frame.get('task', 'N/A')}")

obs = preprocess(frame)

print("=== Running forward pass ===")
with torch.no_grad():
    action = policy.select_action(obs)
    action = postprocess(action)

print(f"Predicted action shape: {action.shape}")
print(f"Predicted action: {action}")

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

img_up = frame["observation.images.up"].permute(1, 2, 0).numpy()
img_up = np.clip(img_up, 0, 1)
axes[0].imshow(img_up)
axes[0].set_title("Up Camera")
axes[0].axis("off")

img_side = frame["observation.images.side"].permute(1, 2, 0).numpy()
img_side = np.clip(img_side, 0, 1)
axes[1].imshow(img_side)
axes[1].set_title("Side Camera")
axes[1].axis("off")

action_np = action.cpu().numpy().flatten()
action_labels = ["J1", "J2", "J3", "J4", "J5", "Grip"]
action_str = ", ".join([f"{l}:{a:.3f}" for l, a in zip(action_labels, action_np[:6])])
fig.suptitle(f"Task: {frame.get('task','')}\nPredicted: [{action_str}]", fontsize=11)

plt.tight_layout()
plt.savefig("pick_and_place_inference.png", dpi=150, bbox_inches="tight")
print("Saved: pick_and_place_inference.png")
