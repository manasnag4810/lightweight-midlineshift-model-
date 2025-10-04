# scripts/train.py

import torch
from torch.utils.data import DataLoader
from models.model import XNORResidualUNet
from scripts.utils import CombinedLossLearnable
import yaml

# Dummy dataset placeholder (replace with your actual dataset)
class DummyDataset(torch.utils.data.Dataset):
    def __init__(self, N=10, shape=(256, 256)):
        self.N = N
        self.shape = shape
    def __len__(self): return self.N
    def __getitem__(self, i):
        img = torch.rand(1, *self.shape)
        mask = torch.randint(0, 2, self.shape)
        return img, mask

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def train(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = XNORResidualUNet().to(device)
    train_dataset = DummyDataset()
    train_loader = DataLoader(train_dataset, batch_size=cfg['train']['batch_size'], shuffle=True)
    loss_fn = CombinedLossLearnable(init_dice_weight=1.0, init_ce_weight=1.0)
    # Make sure to add BOTH model and loss_fn parameters to optimizer!
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(loss_fn.parameters()),
        lr=cfg['train']['learning_rate']
    )
    for epoch in range(cfg['train']['epochs']):
        model.train()
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = loss_fn(outputs, masks)
            loss.backward()
            optimizer.step()
        dice_w, ce_w = loss_fn.get_weights()
        print(f"Epoch {epoch+1}: Loss={loss.item():.4f}, λ1 (Dice)={dice_w:.4f}, λ2 (CE)={ce_w:.4f}")

if __name__ == "__main__":
    cfg = load_config("configs/config.yaml")
    train(cfg)
