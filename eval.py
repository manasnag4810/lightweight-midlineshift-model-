# scripts/eval.py

import torch
from torch.utils.data import DataLoader
import numpy as np
from models.model import XNORResidualUNet
from scripts.utils import dice_score, jaccard_score, compute_midline_shift_error, plot_error_distribution
import yaml
import os

# Dummy dataset placeholder
class DummyDataset(torch.utils.data.Dataset):
    def __init__(self, N=10, shape=(256, 256)):
        self.N = N
        self.shape = shape
    def __len__(self): return self.N
    def __getitem__(self, i):
        img = torch.rand(1, *self.shape)
        mask = torch.randint(0, 2, self.shape)
        meta = {"slice_thickness": 5.0}
        return img, mask, meta

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def evaluate(model, dataloader, device, results_dir):
    model.eval()
    dice_scores = []
    jaccard_scores = []
    mls_errors = []
    with torch.no_grad():
        for batch in dataloader:
            images, masks, meta = batch
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            masks_np = masks.cpu().numpy()
            for i in range(images.size(0)):
                dice = dice_score(preds[i], masks_np[i])
                jac = jaccard_score(preds[i], masks_np[i])
                dice_scores.append(dice)
                jaccard_scores.append(jac)
                mls_err = compute_midline_shift_error(preds[i], masks_np[i], meta[i])
                mls_errors.append(mls_err)
    os.makedirs(results_dir, exist_ok=True)
    plot_error_distribution(mls_errors, results_dir)
    print(f"Dice: {np.mean(dice_scores):.4f}, Jaccard: {np.mean(jaccard_scores):.4f}")
    print(f"MLS Error (mm): mean={np.mean(mls_errors):.4f}, min={np.min(mls_errors):.4f}, max={np.max(mls_errors):.4f}")

if __name__ == "__main__":
    cfg = load_config("configs/config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = XNORResidualUNet().to(device)
    # model.load_state_dict(torch.load(cfg["eval"]["model_checkpoint"], map_location=device))
    test_dataset = DummyDataset()
    test_loader = DataLoader(test_dataset, batch_size=cfg['eval']['batch_size'], shuffle=False)
    evaluate(model, test_loader, device, results_dir=cfg['eval']['results_dir'])
