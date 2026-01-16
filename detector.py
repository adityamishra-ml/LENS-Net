#!/usr/bin/env python3
"""
yolo_with_adaptive_preproc.py (updated)

Changes from original:
 - Removed non-adaptive median filter entirely.
 - Added data augmentations (photometric, jpeg compression, noise, blur, small rotations)
   applied during training only (per-image, per-augmentation-family Bernoulli sampling).
 - Keeps everything else the same: param head, unsharp mask, gamma/alpha transforms,
   two-stage training, copying attrs to wrapper for Ultralytics trainer compatibility.
"""
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import io
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import kornia
from ultralytics import YOLO
from torchvision.transforms import functional as TF

# --------------------------
# Preprocessing module
# --------------------------
class PreprocParamHead(nn.Module):
    """
    Small parameter prediction head.
    Input: downsampled image (B,3,H,W) values in [0,1]
    Output per-image params: gamma, alpha (brightness), denoise_sigma (unused), sharp_amount
    """
    def __init__(self, in_ch=3, hidden=64):
        super().__init__()
        # small conv backbone
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        # FC to params
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 4)
        )
        # default (no-op) targets to regularize to:
        self.register_buffer("defaults", torch.tensor([1.0, 1.0, 0.0, 0.0]))  # gamma, alpha, denoise_sigma (unused), sharp_amount

    def forward(self, x):
        """
        x: downsampled images (B,3,H_small,W_small), range [0,1]
        returns raw preds (B,4)
        """
        b = self.conv(x)
        out = self.fc(b)
        return out  # raw; will be scaled upstream

    def reg_loss(self, pred_params_scaled):
        """
        L2 regularizer toward defaults (scaled params are in their natural ranges)
        pred_params_scaled: (B,4)
        returns scalar tensor (mean over batch)
        """
        return torch.mean((pred_params_scaled - self.defaults.to(pred_params_scaled.device)) ** 2)


# ---------------------------
# Augmentation utilities (PIL-based) - taken / adapted from provided CLIP+GCNN script
# ---------------------------
def clamp_val(x, a, b):
    return max(a, min(b, x))

def pil_to_numpy(img: Image.Image) -> np.ndarray:
    return np.array(img).astype(np.float32) / 255.0

def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def apply_photometric(pil: Image.Image):
    # color jitter like: brightness, contrast, saturation
    enh_b = ImageEnhance.Brightness(pil)
    pil = enh_b.enhance(1.0 + (random.uniform(-0.25, 0.25)))
    enh_c = ImageEnhance.Contrast(pil)
    pil = enh_c.enhance(1.0 + (random.uniform(-0.25, 0.25)))
    enh_s = ImageEnhance.Color(pil)
    pil = enh_s.enhance(1.0 + (random.uniform(-0.25, 0.25)))
    # small HSV-like tweak by converting to HSV and jittering V slightly
    try:
        hsv = pil.convert("HSV")
        h, s, v = hsv.split()
        v = ImageEnhance.Brightness(v).enhance(1.0 + (random.uniform(-0.08, 0.08)))
        hsv = Image.merge("HSV", (h, s, v))
        pil = hsv.convert("RGB")
    except Exception:
        pass
    return pil

def apply_jpeg_compression(pil: Image.Image):
    # compress to JPEG in-memory and reload with random quality
    q = int(random.uniform(30, 95))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    pil2 = Image.open(buf).convert("RGB")
    return pil2

def apply_noise(pil: Image.Image):
    arr = pil_to_numpy(pil)
    # gaussian noise
    sigma = random.uniform(0.01, 0.06)
    noise = np.random.normal(0, sigma, arr.shape).astype(np.float32)
    arr_noisy = arr + noise
    return numpy_to_pil(arr_noisy)

def apply_blur(pil: Image.Image):
    # small defocus/motion-like blur via gaussian blur
    radius = random.uniform(0.5, 1.8)  # small blur
    pil_blur = pil.filter(ImageFilter.GaussianBlur(radius=radius))
    return pil_blur

def apply_small_rotation(pil: Image.Image):
    angle = random.uniform(-5.0, 5.0)
    # don't expand canvas to keep size; use bicubic resample
    return pil.rotate(angle, resample=Image.BICUBIC, expand=False)

# Map augmentation families to functions and default type weights
AUGMENTATION_FAMILIES = {
    "photometric": {
        "fn": apply_photometric,
        "type_weight": 1.0
    },
    "jpeg": {
        "fn": apply_jpeg_compression,
        "type_weight": 0.9
    },
    "noise": {
        "fn": apply_noise,
        "type_weight": 0.8
    },
    "blur": {
        "fn": apply_blur,
        "type_weight": 0.6
    },
    "small_rot": {
        "fn": apply_small_rotation,
        "type_weight": 0.5
    }
}


class PreprocessWrapper(nn.Module):
    """
    Wraps the original YOLO model (the underlying nn.Module) and applies per-image
    differentiable transforms before forwarding into the original model.
    During training (when given a dict with key 'img'), this wrapper replaces the
    dict['img'] with the preprocessed images, calls the base model, and if the base
    returns a loss, adds the preprocessing regularizer to that loss.
    """
    def __init__(self, base_model, device="cpu",
                 downsample_size=64,
                 clamp_eps=1e-6,
                 aug_p_base=0.15,
                 aug_p_scale=0.75):
        super().__init__()
        self.base_model = base_model
        self.device = device
        self.downsample_size = downsample_size
        self.param_head = PreprocParamHead()
        self.clamp_eps = clamp_eps

        # parameter ranges
        self.gamma_min, self.gamma_max = 0.3, 3.0
        self.alpha_min, self.alpha_max = 0.3, 4.0
        self.sigma_min, self.sigma_max = 0.0, 3.0
        self.sharp_min, self.sharp_max = 0.0, 1.2

        # regularizer weights (tune as needed)
        self.lambda_gamma = 0.001
        self.lambda_alpha = 0.001
        self.lambda_sigma = 0.005
        self.lambda_sharp = 0.005

        # scalar to store last batch reg loss
        self.preproc_reg_loss = torch.tensor(0.0)

        # augmentation params
        self.aug_p_base = float(aug_p_base)
        self.aug_p_scale = float(aug_p_scale)

    def _scale_params(self, raw):
        """
        Map raw (B,4) through tanh -> (-1,1) then to natural ranges.
        returns (B,4): [gamma, alpha, sigma, sharp]
        """
        t = torch.tanh(raw)
        gamma = ((t[:, 0] + 1) / 2) * (self.gamma_max - self.gamma_min) + self.gamma_min
        alpha = ((t[:, 1] + 1) / 2) * (self.alpha_max - self.alpha_min) + self.alpha_min
        sigma = ((t[:, 2] + 1) / 2) * (self.sigma_max - self.sigma_min) + self.sigma_min
        sharp = ((t[:, 3] + 1) / 2) * (self.sharp_max - self.sharp_min) + self.sharp_min
        return torch.stack([gamma, alpha, sigma, sharp], dim=1)

    def _tensor_image_to_pil(self, t: torch.Tensor):
        """
        Convert single image tensor t (C,H,W) in range either [0,1] or [0,255] to PIL RGB.
        """
        # bring to CPU
        t_cpu = t.detach().cpu()
        # if values likely >1 assume 0-255
        if t_cpu.max() > 1.0 + 1e-6:
            arr = t_cpu.byte().permute(1,2,0).numpy()
            return Image.fromarray(arr).convert("RGB")
        else:
            # 0-1 float
            arr = (t_cpu.clamp(0.0, 1.0).permute(1,2,0).mul(255.0).byte().numpy())
            return Image.fromarray(arr).convert("RGB")

    def _pil_to_tensor_image(self, pil: Image.Image, target_dtype=torch.float32, device=None):
        """
        Convert PIL -> tensor (C,H,W) float in [0,1] as float32 by default.
        """
        t = TF.to_tensor(pil)  # float in [0,1]
        if device is not None:
            t = t.to(device)
        if target_dtype is not None:
            t = t.type(target_dtype)
        return t

    def _apply_augmentations_to_pil(self, pil: Image.Image):
        """
        Apply augmentation families to PIL image per Bernoulli draws.
        p_for_aug = clamp(p_base * type_weight, 0.05, 0.95)
        """
        pil_aug = pil
        for family, info in AUGMENTATION_FAMILIES.items():
            type_weight = info["type_weight"]
            fn = info["fn"]
            p_for_aug = clamp_val(self.aug_p_base * type_weight, 0.05, 0.95)
            if random.random() < p_for_aug:
                try:
                    pil_aug = fn(pil_aug)
                except Exception:
                    # skip augment on failure
                    pass
        return pil_aug

    def forward(self, imgs, targets=None, imgsz=None, **kwargs):
        """
        imgs: either a Tensor (B,C,H,W) or a training dict (with key 'img').
        Returns whatever base_model returns. If training dict is passed and base_model
        returns a loss, we add the preprocessing regularizer to that loss.
        """
        # Handle training dict vs tensor input
        is_training_dict = isinstance(imgs, dict)
        if is_training_dict:
            x_in = imgs.get("img", None)
            if x_in is None:
                raise ValueError("Training dict provided but 'img' key not found.")
        else:
            x_in = imgs

        # normalize to [0,1] floats
        x = x_in.float()
        if x.max() > 1.0 + 1e-6:
            x = x / 255.0

        B, C, H, W = x.shape

        # --------------------------
        # TRAINING-TIME AUGMENTATIONS (PIL-based), applied only when training dict is used
        # --------------------------
        if is_training_dict:
            # For each image in batch, convert to PIL, apply augmentations, convert back
            augmented_imgs = []
            for i in range(B):
                try:
                    pil = self._tensor_image_to_pil(x[i])
                    pil_aug = self._apply_augmentations_to_pil(pil)
                    t_aug = self._pil_to_tensor_image(pil_aug, target_dtype=torch.float32, device=x.device)
                    # ensure same H,W (crop/pad if necessary) - resize/pad to original H,W if changed
                    if t_aug.shape[1] != H or t_aug.shape[2] != W:
                        t_aug = TF.resize(t_aug, [H, W])
                    augmented_imgs.append(t_aug)
                except Exception:
                    # on failure, fallback to original tensor
                    augmented_imgs.append(x[i])
            x = torch.stack(augmented_imgs, dim=0)  # (B,C,H,W)

        # ---------- predict per-image params from downsampled copy ----------
        x_small = F.interpolate(x, size=(self.downsample_size, self.downsample_size),
                                mode='bilinear', align_corners=False)
        raw_params = self.param_head(x_small)  # (B,4)
        params = self._scale_params(raw_params)  # (B,4)
        gamma = params[:, 0].view(B, 1, 1, 1)
        alpha = params[:, 1].view(B, 1, 1, 1)
        sigma = params[:, 2]  # kept for compatibility but not used
        sharp = params[:, 3].view(B, 1, 1, 1)

        # ---------- No denoising step (explicitly removed) ----------
        x_input_for_sharp = x  # use the possibly-augmented original image

        # 2) Unsharp mask: I + amount * (I - GaussianBlur(I, sigma_unsharp))
        unsharped = []
        for i in range(B):
            amt = float(sharp[i].item())
            if amt <= 1e-6:
                unsharped.append(x_input_for_sharp[i:i+1])
            else:
                sigma_u = max(0.5, 0.5)  # keep a fixed small sigma for the blur used in unsharp (0.5)
                # choose kernel size based on sigma_u
                k = max(3, int(2 * round(3 * sigma_u) + 1))
                blurred = kornia.filters.gaussian_blur2d(x_input_for_sharp[i:i+1], kernel_size=(k, k),
                                                         sigma=(sigma_u, sigma_u), border_type='reflect')
                u = x_input_for_sharp[i:i+1] + amt * (x_input_for_sharp[i:i+1] - blurred)
                unsharped.append(u)
        x_u = torch.cat(unsharped, dim=0)

        # 3) Gamma correction and brightness (adaptive)
        x_g = torch.clamp(x_u, min=self.clamp_eps) ** gamma
        x_b = x_g * alpha
        x_final = torch.clamp(x_b, 0.0, 1.0)

        # compute preprocessing regularizer (mean over batch)
        pred_params = torch.stack([gamma.view(-1), alpha.view(-1), sigma.view(-1), sharp.view(-1)], dim=1)
        per_param_sq = (pred_params - self.param_head.defaults.to(pred_params.device)) ** 2
        per_param_mean = per_param_sq.mean(dim=0)
        weight_vec = torch.tensor([self.lambda_gamma, self.lambda_alpha,
                                   self.lambda_sigma, self.lambda_sharp],
                                  device=per_param_mean.device)
        reg_weighted = (per_param_mean * weight_vec).sum()
        # store scalar tensor
        self.preproc_reg_loss = reg_weighted

        # prepare images in the scale base model expects (keep same convention as before)
        x_for_model = x_final * 255.0

        # Training path: replace dict['img'], call base_model, add reg to returned loss if present
        if is_training_dict:
            train_dict = dict(img=x_for_model, **{k: v for k, v in imgs.items() if k != "img"})
            out = self.base_model(train_dict, **kwargs)
            try:
                if isinstance(out, dict):
                    if "loss" in out and torch.is_tensor(out["loss"]):
                        out["loss"] = out["loss"] + self.preproc_reg_loss
                    elif "tloss" in out and torch.is_tensor(out["tloss"]):
                        out["tloss"] = out["tloss"] + self.preproc_reg_loss
                    return out
                if isinstance(out, (list, tuple)) and len(out) > 0 and torch.is_tensor(out[0]):
                    out0 = out[0] + self.preproc_reg_loss
                    return tuple([out0] + list(out[1:]))
                if torch.is_tensor(out):
                    return out + self.preproc_reg_loss
            except Exception:
                return out
            return out
        else:
            # Inference / predict path
            return self.base_model(x_for_model, **kwargs)


# --------------------------
# CLI and main
# --------------------------
def main(args):
    data_yaml = Path(args.data)
    weights = Path(args.weights)
    assert data_yaml.exists(), f"data yaml not found: {data_yaml}"
    assert weights.exists(), f"weights file not found: {weights}"

    device = args.device if args.device != "cpu" else "cpu"

    # load ultralytics YOLO wrapper
    yolo = YOLO(str(weights))  # loads model object

    # Access the underlying nn.Module
    base_nn = yolo.model  # the underlying nn.Module (ultralytics keeps it here)

    # Wrap it with preprocessing wrapper
    wrapped = PreprocessWrapper(base_nn, device=device,
                                downsample_size=args.downsample_size,
                                clamp_eps=1e-6,
                                aug_p_base=args.aug_p_base,
                                aug_p_scale=args.aug_p_scale)

    # --- Important: copy key attributes from base_nn onto the wrapper so Ultralytics' trainer can access them ---
    attrs_to_copy = [
        "yaml", "names", "nc", "model", "stride", "anchors", "device", "half", "dtype"
    ]
    for a in attrs_to_copy:
        if hasattr(base_nn, a):
            try:
                setattr(wrapped, a, getattr(base_nn, a))
            except Exception:
                # ignore attributes we can't copy
                pass

    # move wrapper to correct device if necessary
    try:
        dev = torch.device("cuda:" + str(device)) if (device != "cpu" and device is not None and str(device).isdigit()) else torch.device(device)
    except Exception:
        dev = torch.device(device)
    wrapped.to(dev)

    # replace the underlying model in the YOLO object
    yolo.model = wrapped

    # -------------------------
    # Two-stage training:
    #  - Stage 1: freeze backbone (base_model) -> train only param head
    #  - Stage 2: unfreeze backbone -> joint training
    # -------------------------
    # Stage 1: freeze base model params
    print(f"Stage 1: freezing backbone parameters and training param head for {args.head_epochs} epochs")
    for p in wrapped.base_model.parameters():
        p.requires_grad = False
    # Ensure param head is trainable
    for p in wrapped.param_head.parameters():
        p.requires_grad = True

    # (Optional) print trainable parameter counts
    def count_trainable_params(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    print("Trainable params in param_head:", count_trainable_params(wrapped.param_head))
    print("Trainable params in backbone (should be 0):", count_trainable_params(wrapped.base_model))

    # Run stage 1 training (head only)
    yolo.train(
        data=str(data_yaml),
        epochs=args.head_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.run_name + "_stage1",
        device=args.device,
        workers=args.workers
    )

    # Stage 2: unfreeze backbone for joint training
    print(f"Stage 2: unfreezing backbone and training joint model for {args.joint_epochs} epochs")
    for p in wrapped.base_model.parameters():
        p.requires_grad = True
    # param_head remains trainable

    print("Trainable params in param_head:", count_trainable_params(wrapped.param_head))
    print("Trainable params in backbone:", count_trainable_params(wrapped.base_model))

    # Run stage 2 training (joint)
    yolo.train(
        data=str(data_yaml),
        epochs=args.joint_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.run_name + "_stage2",
        device=args.device,
        workers=args.workers
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset/data.yaml", help="path to data.yaml")
    p.add_argument("--weights", default="yolov8s.pt", help="pretrained weights")
    p.add_argument("--head-epochs", type=int, default=10, help="epochs to train param head (backbone frozen)")
    p.add_argument("--joint-epochs", type=int, default=50, help="epochs to train joint model after unfreeze")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--project", default="runs/train", help="Ultralytics project folder")
    p.add_argument("--run-name", dest="run_name", default="exp", help="run name")
    p.add_argument("--device", default="0", help="device (e.g. 0 or cpu)")
    p.add_argument("--workers", type=int, default=8, help="dataloader workers")
    p.add_argument("--reg-weight", type=float, default=0.5, help="global multiplier for preprocessing regularizer (not used directly in this wrapper - tune lambda_* instead)")
    # augmentation related
    p.add_argument("--aug-p-base", type=float, default=0.15, help="Base augmentation probability p_base (applied uniformly to images)")
    p.add_argument("--aug-p-scale", type=float, default=0.75, help="Augmentation scale p_scale (reserved for future rarity scaling)")
    p.add_argument("--downsample-size", type=int, default=64, help="downsample size for param head input")
    args = p.parse_args()
    main(args)

"""
for testing on test set: yolo val model=runs/train/exp/weights/best.pt data=dataset/data.yaml split=test
"""
