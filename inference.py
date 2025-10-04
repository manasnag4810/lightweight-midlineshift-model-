# scripts/inference.py

import torch
import numpy as np
from models.model import XNORResidualUNet
from scripts.utils import preprocess_image, compute_midline_shift
from skimage.io import imread
import argparse
import yaml
import os

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def run_inference(model, image_paths, device, results_dir):
    os.makedirs(results_dir, exist_ok=True)
    model.eval()
    for img_path in image_paths:
        image = imread(img_path)
        image = preprocess_image(image)
        image_tensor = torch.from_numpy(image).float().to(device)
        with torch.no_grad():
            output = model(image_tensor)
            pred_mask = torch.argmax(output, dim=1).cpu().numpy()[0]
        mls = compute_midline_shift(pred_mask)
        np.save(os.path.join(results_dir, os.path.basename(img_path).replace('.png', '_mask.npy')), pred_mask)
        print(f"{img_path} - Predicted MLS: {mls:.3f} mm")
    print("Inference complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/config.yaml', type=str)
    parser.add_argument('--images', nargs='+', required=True, help='Paths to images for inference')
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = XNORResidualUNet().to(device)
    # model.load_state_dict(torch.load(cfg["eval"]["model_checkpoint"], map_location=device))
    run_inference(model, args.images, device, results_dir=cfg["inference"]["results_dir"])
