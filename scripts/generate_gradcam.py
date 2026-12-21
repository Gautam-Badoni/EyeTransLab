"""Generate a Grad-CAM attention map for an Experiment 2 ConvNeXt-Tiny checkpoint."""
from pathlib import Path
import argparse
from torchvision import transforms
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

from src.utils import load_config, get_device, ensure_dir

from src.models import build_model


def main():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM for ConvNeXt-Tiny")
    parser.add_argument("--config", default="configs/convnext_exp2.yaml")
    parser.add_argument("--image", required=True, help="Path to one eye image")
    parser.add_argument("--class-index", type=int, default=None,
                        help="Optional target class index; default is predicted class")
    parser.add_argument("--output", default="outputs/convnext_exp2/gradcam")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_name = cfg.get("run_name", "convnext_exp2")
    checkpoint_path = Path("checkpoints") / run_name / "best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Make sure the Experiment 2 best.pth file is in this location."
        )
    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    device = get_device(cfg.get("device", "auto"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    classes = checkpoint.get("classes")
    if not classes:
        raise KeyError("The checkpoint does not contain the saved class names.")

    model_cfg = dict(cfg)
    model_cfg["pretrained"] = False
    model, model_name = build_model("convnext", model_cfg, len(classes))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device).eval()

    # Last ConvNeXt stage gives a spatial feature map for Grad-CAM.
    target_layer = model.stages[-1]
    captured = {}

    def forward_hook(_module, _inputs, output):
        captured["activation"] = output
        output.register_hook(lambda grad: captured.__setitem__("gradient", grad))

    handle = target_layer.register_forward_hook(forward_hook)

    with Image.open(image_path) as image_file:
        image = image_file.convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])
    input_tensor = transform(image).unsqueeze(0).to(device)

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)
            predicted_index = int(probabilities.argmax(dim=1).item())
            target_index = (predicted_index if args.class_index is None
                            else args.class_index)
            if not 0 <= target_index < len(classes):
                raise ValueError(f"class-index must be between 0 and {len(classes)-1}")
            logits[0, target_index].backward()
    finally:
        handle.remove()

    activations = captured["activation"].detach()
    gradients = captured["gradient"].detach()
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(cfg["image_size"], cfg["image_size"]),
                        mode="bilinear", align_corners=False)
    cam = cam[0, 0].cpu().numpy()
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()

    base = image.resize((cfg["image_size"], cfg["image_size"]))
    base_np = np.asarray(base).astype(np.float32) / 255.0
    heatmap = plt.get_cmap("jet")(cam)[..., :3]
    overlay = np.clip(0.55 * base_np + 0.45 * heatmap, 0, 1)

    output_dir = Path(args.output)
    ensure_dir(output_dir)
    output_path = output_dir / f"{image_path.stem}_gradcam.png"

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(base_np)
    axes[0].set_title("Original image")
    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Grad-CAM heatmap")
    axes[2].imshow(overlay)
    axes[2].set_title("Attention overlay")
    for ax in axes:
        ax.axis("off")
    confidence = float(probabilities[0, predicted_index].detach().cpu())
    fig.suptitle(
        f"{model_name} | Predicted: {classes[predicted_index]} "
        f"({confidence:.2%}) | CAM target: {classes[target_index]}"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Model: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Predicted class: {classes[predicted_index]} ({confidence:.4f})")
    print(f"Grad-CAM target class: {classes[target_index]}")
    print(f"Saved attention map: {output_path}")


if __name__ == "__main__":
    main()
