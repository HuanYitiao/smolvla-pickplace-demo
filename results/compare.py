import torch
import numpy as np
import matplotlib.pyplot as plt
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

device = torch.device("cuda")
dataset = LeRobotDataset("lerobot/svla_so101_pickplace")

def load_base(model_path):
    """Base model: remap camera keys"""
    policy = SmolVLAPolicy.from_pretrained(model_path).to(device).eval()
    cam1 = policy.config.input_features.pop("observation.images.camera1")
    cam2 = policy.config.input_features.pop("observation.images.camera2")
    policy.config.input_features.pop("observation.images.camera3", None)
    policy.config.input_features["observation.images.up"] = cam1
    policy.config.input_features["observation.images.side"] = cam2
    preprocess, postprocess = make_pre_post_processors(
        policy.config, model_path,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, preprocess, postprocess

def load_finetuned(model_path):
    """Fine-tuned model: already has camera1/camera2 from training rename_map"""
    policy = SmolVLAPolicy.from_pretrained(model_path).to(device).eval()
    preprocess, postprocess = make_pre_post_processors(
        policy.config, model_path,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, preprocess, postprocess

print("Loading base model...")
base_policy, base_pre, base_post = load_base("lerobot/smolvla_base")

print("Loading fine-tuned model (1000 steps)...")
ft_policy, ft_pre, ft_post = load_finetuned("outputs/smolvla_pickplace/checkpoints/last/pretrained_model")

# Episode 0
ep0_start = dataset.meta.episodes["dataset_from_index"][0]
ep0_end = dataset.meta.episodes["dataset_to_index"][0]

n_samples = 8
indices = np.linspace(ep0_start, ep0_end - 1, n_samples, dtype=int)

base_actions = []
ft_actions = []
gt_actions = []

for idx in indices:
    frame = dict(dataset[int(idx)])
    gt_actions.append(frame["action"].numpy())

    # Base: uses up/side keys
    obs_base = base_pre(dict(dataset[int(idx)]))
    with torch.no_grad():
        a = base_policy.select_action(obs_base)
        a = base_post(a)
    base_actions.append(a.cpu().numpy().flatten())
    base_policy.reset()

    # Fine-tuned: rename up->camera1, side->camera2 before preprocess
    ft_frame = dict(dataset[int(idx)])
    ft_frame["observation.images.camera1"] = ft_frame.pop("observation.images.up")
    ft_frame["observation.images.camera2"] = ft_frame.pop("observation.images.side")
    obs_ft = ft_pre(ft_frame)
    with torch.no_grad():
        a = ft_policy.select_action(obs_ft)
        a = ft_post(a)
    ft_actions.append(a.cpu().numpy().flatten())
    ft_policy.reset()

base_actions = np.array(base_actions)
ft_actions = np.array(ft_actions)
gt_actions = np.array(gt_actions)
t_steps = indices - ep0_start

labels = ["J1", "J2", "J3", "J4", "J5", "Grip"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for j in range(6):
    ax = axes[j // 3][j % 3]
    ax.plot(t_steps, gt_actions[:, j], "b-o", label="GT", markersize=4)
    ax.plot(t_steps, base_actions[:, j], "r--x", label="Base", markersize=4)
    ax.plot(t_steps, ft_actions[:, j], "g-s", label="FT-1k", markersize=4)
    ax.set_title(labels[j], fontsize=12)
    ax.tick_params(labelsize=8)
    if j == 0:
        ax.legend(fontsize=8)

fig.suptitle("SmolVLA: Base vs Fine-tuned (1000 steps) vs Ground Truth\nTask: pink lego brick into the transparent box", fontsize=13)
plt.tight_layout()
plt.savefig("base_vs_finetuned.png", dpi=150, bbox_inches="tight")
print("Saved: base_vs_finetuned.png")
