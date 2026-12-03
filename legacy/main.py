import cv2
import glob
import argparse
import numpy as np
from PIL import Image
import torch
import matplotlib.pyplot as plt
import sys, os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DEPTH_ANYTHING_INNER = os.path.join(PROJECT_ROOT, "Depth-Anything-V2")
DEPTH_PACKAGE = os.path.join(DEPTH_ANYTHING_INNER, "depth_anything_v2")

if not os.path.isdir(DEPTH_PACKAGE):
    raise RuntimeError(f"DepthAnythingV2 package not found at {DEPTH_PACKAGE}")

sys.path.insert(0, DEPTH_ANYTHING_INNER)

SAM_OUTER = os.path.join(PROJECT_ROOT, "SAM", "sam3", "sam3")
sys.path.insert(0, SAM_OUTER)

from depth_anything_v2.dpt import DepthAnythingV2
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

TEXT_PROMPT = "wet portion or waterfront on the cement cube surface"

def apply_mask(image_np, mask_tensor):
    mask_np = mask_tensor.squeeze().cpu().numpy()
    mask_bin = mask_np > 0.5
    masked = np.zeros_like(image_np)
    masked[mask_bin] = image_np[mask_bin]
    return masked, mask_bin.astype(np.uint8) * 255

def create_overlay(image_np, mask_bin):
    overlay = image_np.copy()
    overlay[mask_bin] = [0, 0, 255]
    return overlay

def run_pipeline(image_path, depth_model, sam_processor, cmap, outdir, input_size, grayscale):
    pil_img = Image.open(image_path).convert("RGB")
    image_np = np.array(pil_img)[:, :, ::-1]

    state = sam_processor.set_image(pil_img)
    output = sam_processor.set_text_prompt(state=state, prompt=TEXT_PROMPT)
    masks = output["masks"]
    if len(masks) == 0:
        print("No mask found:", image_path)
        return

    mask = masks[0]
    masked_image, mask_binary = apply_mask(image_np, mask)
    overlay = create_overlay(image_np, mask_binary > 0)

    depth = depth_model.infer_image(masked_image, input_size)
    depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255
    depth = depth.astype(np.uint8)

    if grayscale:
        depth_vis = np.stack([depth] * 3, axis=-1)
    else:
        depth_vis = (cmap(depth)[:, :, :3] * 255).astype(np.uint8)
        depth_vis = depth_vis[:, :, ::-1]

    base = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(outdir, exist_ok=True)

    cv2.imwrite(os.path.join(outdir, f"{base}_mask.png"), mask_binary)
    cv2.imwrite(os.path.join(outdir, f"{base}_overlay.png"), overlay)
    cv2.imwrite(os.path.join(outdir, f"{base}_masked.png"), masked_image)
    cv2.imwrite(os.path.join(outdir, f"{base}_depth.png"), depth_vis)

    print("Saved:", base)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-path", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="outputs")
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--encoder", type=str, default="vitl", choices=["vits", "vitb", "vitl", "vitg"])
    parser.add_argument("--grayscale", action="store_true")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]}
    }

    depth_model = DepthAnythingV2(**model_configs[args.encoder])
    depth_model.load_state_dict(torch.load(f"checkpoints/depth_anything_v2_{args.encoder}.pth", map_location="cpu"))
    depth_model = depth_model.to(DEVICE).eval()

    cmap = plt.get_cmap("Spectral_r")

    sam_model = build_sam3_image_model()
    sam_processor = Sam3Processor(sam_model)

    if os.path.isfile(args.img_path):
        if args.img_path.endswith(".txt"):
            with open(args.img_path, "r") as f:
                images = f.read().splitlines()
        else:
            images = [args.img_path]
    else:
        images = glob.glob(os.path.join(args.img_path, "**/*"), recursive=True)

    images = [f for f in images if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]
    print("Found", len(images), "images")

    for idx, file in enumerate(images):
        print(f"Processing {idx+1}/{len(images)}:", file)
        run_pipeline(
            image_path=file,
            depth_model=depth_model,
            sam_processor=sam_processor,
            cmap=cmap,
            outdir=args.outdir,
            input_size=args.input_size,
            grayscale=args.grayscale
        )

    print("Done")
