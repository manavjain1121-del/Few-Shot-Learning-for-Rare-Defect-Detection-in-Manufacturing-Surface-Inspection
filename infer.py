"""Single-image manufacturing surface inspection CLI with Grad-CAM & Bounding-Box Overlay."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms

from config import FSLConfig
from data.episodic_sampler import SurfaceDefectDataset
from models.backbone import MultiScaleSurfaceBackbone
from models.gradcam_localizer import compute_prototype_gradcam, extract_defect_bboxes
from models.prototypical_net import SpatialPrototypicalNet


@torch.no_grad()
def build_support_bank(
    model: SpatialPrototypicalNet, support_dir: Path, cfg: FSLConfig, k_shot: int, device: torch.device
):
    dataset = SurfaceDefectDataset(support_dir, cfg.defect_classes, cfg.image_size)
    sup_imgs, sup_masks = [], []
    for cls_idx in range(len(cfg.defect_classes)):
        indices = dataset.class_indices[cls_idx][:k_shot]
        for idx in indices:
            img, msk, _ = dataset[idx]
            sup_imgs.append(img)
            sup_masks.append(msk)
    sup_imgs_t = torch.stack(sup_imgs).to(device)
    sup_masks_t = torch.stack(sup_masks).to(device)
    return model.compute_prototypes(sup_imgs_t, len(cfg.defect_classes), k_shot, sup_masks_t)


def inspect_image(
    image_path: Path,
    support_dir: Path,
    checkpoint: Path,
    k_shot: int,
    out_path: Path,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = FSLConfig()

    backbone = MultiScaleSurfaceBackbone(pretrained=not checkpoint.exists(), proj_dim=cfg.proj_dim)
    model = SpatialPrototypicalNet(backbone, distance_metric=cfg.distance_metric, temperature=cfg.temperature).to(device)
    if checkpoint.exists():
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
    model.eval()

    prototypes, variances = build_support_bank(model, support_dir, cfg, k_shot, device)

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    rgb = cv2.cvtColor(cv2.resize(bgr, cfg.image_size), cv2.COLOR_BGR2RGB)
    preprocess = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )
    qry_tensor = preprocess(rgb).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        q_spatial, _ = model.backbone(qry_tensor)
        q_desc = model.pool_support_descriptor(q_spatial, None)
        logits = model.score_embeddings(q_desc, prototypes, variances)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_class = cfg.defect_classes[pred_idx]
    cam = compute_prototype_gradcam(model, qry_tensor, prototypes, pred_idx)
    boxes = extract_defect_bboxes(cam, threshold=cfg.anomaly_threshold)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Render heatmap + bounding boxes on inspection image
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.62, heatmap, 0.38, 0)
    for x, y, w, h, peak in boxes[:3]:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 215, 255), 2)
        cv2.putText(
            vis,
            f"{pred_class} ({peak:.2f})",
            (x, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 215, 255),
            1,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    print(f"Prediction: {pred_class} ({probs[pred_idx]*100:.2f}%) | Boxes: {len(boxes)} | Latency: {latency_ms:.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--support_dir", type=Path, default=Path("./dataset"))
    parser.add_argument("--checkpoint", type=Path, default=Path("./checkpoints/best_protonet.pt"))
    parser.add_argument("--k_shot", type=int, default=5)
    parser.add_argument("--out_path", type=Path, default=Path("./outputs/inspection_overlay.png"))
    args = parser.parse_args()
    inspect_image(args.image, args.support_dir, args.checkpoint, args.k_shot, args.out_path)
