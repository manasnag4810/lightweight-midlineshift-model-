# models/model.py

import torch
import torch.nn as nn
from models.blocks import BinaryResidualBlock

class XNORResidualUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, features=[32, 64, 128, 256]):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        # Encoder
        for feat in features:
            self.encoder.append(BinaryResidualBlock(in_channels, feat))
            in_channels = feat
        # Bottleneck
        self.bottleneck = BinaryResidualBlock(features[-1], features[-1]*2)
        # Decoder
        for feat in reversed(features):
            self.decoder.append(nn.ConvTranspose2d(feat*2, feat, kernel_size=2, stride=2))
            self.decoder.append(BinaryResidualBlock(feat*2, feat))
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skips = []
        for down in self.encoder:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]
        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)
            x = torch.cat((x, skips[idx//2]), dim=1)
            x = self.decoder[idx+1](x)
        return self.final_conv(x)
