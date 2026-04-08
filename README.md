# SmolVLA Pick-and-Place Fine-tuning Demo

Fine-tuning [SmolVLA](https://huggingface.co/lerobot/smolvla_base) (450M VLA model) on SO-101 robot arm pick-and-place task using [LeRobot](https://github.com/huggingface/lerobot).

## Results

### Base model vs Fine-tuned (1k & 5k steps) vs Ground Truth
![compare](results/compare_all.png)

- **Red (Base)**: Pre-trained model outputs near-zero actions — no task-specific knowledge
- **Green (FT-1k)**: After 1000 steps (~4 min), predictions begin tracking ground truth
- **Purple (FT-5k)**: After 5000 steps (~39 min), predictions closely match ground truth across all joints

### Single-frame inference
![single](results/pick_and_place_inference.png)

### Multi-step inference (Episode 0)
![multi](results/multi_step_inference.png)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "lerobot[smolvla]" matplotlib
```

## Training

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=lerobot/svla_so101_pickplace \
  --batch_size=4 --steps=5000 \
  --policy.device=cuda \
  --rename_map='{"observation.images.up": "observation.images.camera1", "observation.images.side": "observation.images.camera2"}'
```

## Key Takeaway

VLA pre-training provides visual and language understanding, but the action space must be adapted to the target robot through fine-tuning. Even 1000 steps of training dramatically improves action prediction, demonstrating efficient transfer learning.

## Hardware
- NVIDIA RTX 3500 Ada (12GB VRAM)
- Training: ~8 steps/sec, 5000 steps in ~39 minutes
