# scripts/preprocess.py

import os
import numpy as np
import pydicom
import argparse
from skimage.io import imsave
from skimage.transform import resize
from tqdm import tqdm
import yaml

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def preprocess_dicom_folder(input_folder, output_img_dir, output_mask_dir, image_size):
    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_mask_dir, exist_ok=True)
    dicom_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.dcm')]
    for fname in tqdm(dicom_files, desc="Processing DICOMs"):
        fpath = os.path.join(input_folder, fname)
        dcm = pydicom.dcmread(fpath)
        img = dcm.pixel_array.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img_resized = resize(img, image_size, mode='reflect', preserve_range=True)
        img_out_path = os.path.join(output_img_dir, fname.replace('.dcm', '.png'))
        imsave(img_out_path, (img_resized * 255).astype(np.uint8))
        # If mask exists, process as above...

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml", type=str)
    args = parser.parse_args()
    cfg = load_config(args.config)
    preprocess_dicom_folder(
        input_folder=cfg["data"]["raw_dir"],
        output_img_dir=cfg["data"]["processed_img_dir"],
        output_mask_dir=cfg["data"]["processed_mask_dir"],
        image_size=tuple(cfg["data"]["image_size"])
    )
    print("Preprocessing complete.")
