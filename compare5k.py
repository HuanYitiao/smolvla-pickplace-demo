import torch
import numpy as np
import matplotlib.pyplot as plt
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

device = torch.device("cuda")
dataset = LeRobotDataset("lerobot/svla_so101_pickplace")

def load_base(model_path):
    policy = SmolVLAPolicy.from_pretrained(model_path).to(device).eval()
    cam1 = policy.config.input_features.pop("observation.images.camera1")
    cam2 = policy.config.input_features.pop("observation.images.camera2")
    policy.config.input_features.pop("observation.images.camera3", None)
    policy.config.input_features["observation.images.up"] = cam1
    policy.config.input_features["observation.images.side"] = cam2
    pre, post = make_pre_post_processors(
        policy.config, model_path,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, pre, post

def load_finetuned(model_path):
    policy = SmolVLAPolicy.from_pretrained(model_path).to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config, model_path,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, pre, post

def run_inference(policy, pre, post, frame, needs_rename):
    f = dict(frame)
    if needs_rename:
        f["observation.images.camera1"] = f.pop("observation.images.up")
        f["observation.images.camera2"] = f.pop("observation.images.side")
    obs = pre(f)
    with torch.no_grad():
        a = policy.select_action(obs)
        a = post(a)
    policy.reset()
    return a.cpu().numpy().flatten()

print("Loading models...")
base_p, base_pre, base_post = load_base("lerobot/smolvla_base")
ft1k_p, ft1k_pre, ft1k_post = load_finetuned("outputs/smolvla_pickplace/checkpoints/last/pretrained_model")
ft5k_p, ft5k_pre, ft5k_post = load_finetuned("outputs/smolvla_pickplace_5k/checkpoints/last/pretrained_model")

ep0_start = dataset.meta.episodes["dataset_from_index"][0]
ep0_end = dataset.meta.episodes["dataset_to_index"][0]
n_samples = 8
indices = np.linspace(ep0_start, ep0_end - 1, n_samples, dtype=int)

base_a, ft1k_a, ft5k_a, gt_a = [], [], [], []

for idx in indices:
    frame = dataset[int(idx)]
    gt_a.append(frame["action"].numpy())
    base_a.append(run_inference(base_p, base_pre, base_post, frame, False))
    ft1k_a.append(run_inference(ft1k_p, ft1k_pre, ft1k_post, frame, True))
    ft5k_a.append(run_inference(ft5k_p, ft5k_pre, ft5k_post, frame, True))

base_a, ft1k_a, ft5k_a, gt_a = map(np.array, [base_a, ft1k_a, ft5k_a, gt_a])
t = indices - ep0_start

labels = ["J1", "J2", "J3", "J4", "J5", "Grip"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

for j in range(6):
    ax = axes[j // 3][j % 3]
    ax.plot(t, gt_a[:, j], "b-o", label="GT", markersize=4, linewidth=2)
    ax.plot(t, base_a[:, j], "r--x", label="Base", markersize=4, alpha=0.7)
    ax.plot(t, ft1k_a[:, j], "g--s", label="FT-1k", markersize=4, alpha=0.7)
    ax.plot(t, ft5k_a[:, j], "m-d", label="FT-5k", markersize=4, linewidth=1.5)
    ax.set_title(labels[j], fontsize=12)
    ax.set_xlabel("Frame", fontsize=9)
    ax.tick_params(labelsize=8)
    if j == 0:
        ax.legend(fontsize=8)

fig.suptitle("SmolVLA Pick-and-Place: Base vs FT-1k vs FT-5k vs Ground Truth\nTask: pink lego brick into the transparent box", fontsize=13)
plt.tight_layout()
plt.savefig("compare_all.png", dpi=150, bbox_inches="tight")
print("Saved: compare_all.png")
