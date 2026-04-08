import torch
import numpy as np
import matplotlib.pyplot as plt
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

model_id = "lerobot/smolvla_base"
device = torch.device("cuda")

# Load
policy = SmolVLAPolicy.from_pretrained(model_id).to(device).eval()

# Remap
cam1_feat = policy.config.input_features.pop("observation.images.camera1")
cam2_feat = policy.config.input_features.pop("observation.images.camera2")
policy.config.input_features.pop("observation.images.camera3", None)
policy.config.input_features["observation.images.up"] = cam1_feat
policy.config.input_features["observation.images.side"] = cam2_feat

preprocess, postprocess = make_pre_post_processors(
    policy.config, model_id,
    preprocessor_overrides={"device_processor": {"device": str(device)}},
)

dataset = LeRobotDataset("lerobot/svla_so101_pickplace")

# Get episode 0 frame indices
ep0_start = dataset.meta.episodes["dataset_from_index"][0]
ep0_end = dataset.meta.episodes["dataset_to_index"][0]
ep_len = ep0_end - ep0_start
print(f"Episode 0: frames {ep0_start}-{ep0_end} ({ep_len} frames)")

# Sample 8 evenly spaced frames
n_samples = 8
indices = np.linspace(ep0_start, ep0_end - 1, n_samples, dtype=int)

fig, axes = plt.subplots(3, 8, figsize=(24, 9))
all_actions = []
all_gt_actions = []

for i, idx in enumerate(indices):
    frame = dict(dataset[int(idx)])
    obs = preprocess(frame)

    with torch.no_grad():
        action = policy.select_action(obs)
        action = postprocess(action)

    action_np = action.cpu().numpy().flatten()
    all_actions.append(action_np)
    all_gt_actions.append(frame["action"].numpy())

    # Up camera
    img_up = frame["observation.images.up"].permute(1, 2, 0).numpy()
    axes[0][i].imshow(np.clip(img_up, 0, 1))
    axes[0][i].set_title(f"t={idx - ep0_start}", fontsize=9)
    axes[0][i].axis("off")

    # Side camera
    img_side = frame["observation.images.side"].permute(1, 2, 0).numpy()
    axes[1][i].imshow(np.clip(img_side, 0, 1))
    axes[1][i].axis("off")

    # Reset policy state between frames
    policy.reset()

axes[0][0].set_ylabel("Up Cam", fontsize=10)
axes[1][0].set_ylabel("Side Cam", fontsize=10)

# Plot predicted vs ground truth actions
all_actions = np.array(all_actions)
all_gt_actions = np.array(all_gt_actions)
labels = ["J1", "J2", "J3", "J4", "J5", "Grip"]
t_steps = indices - ep0_start

for j in range(6):
    axes[2][j].plot(t_steps, all_gt_actions[:, j], "b-o", label="GT", markersize=3)
    axes[2][j].plot(t_steps, all_actions[:, j], "r--x", label="Pred", markersize=3)
    axes[2][j].set_title(labels[j], fontsize=9)
    axes[2][j].tick_params(labelsize=7)
    if j == 0:
        axes[2][j].legend(fontsize=7)

# Hide extra subplots
for j in range(6, 8):
    axes[2][j].axis("off")

fig.suptitle("SmolVLA Pick-and-Place Inference: Episode 0\nTask: pink lego brick into the transparent box", fontsize=13)
plt.tight_layout()
plt.savefig("multi_step_inference.png", dpi=150, bbox_inches="tight")
print("Saved: multi_step_inference.png")
plt.tight_layout()
plt.savefig("multi_step_inference.png", dpi=150, bbox_inches="tight")
print("Saved: multi_step_inference.png")
