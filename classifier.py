#!/usr/bin/env python3
"""
Combined CLIP + GCNN (shape/color nodes) + classifier training script.

Pipeline (modified):
  cropped images (folder-per-class) --> CLIP embeddings (image + prompt texts)
    --> CA1: cross-attention (image queries text-prompts)
    --> node construction: [Global (CLIP img_emb), Shape_node, Color_node] (shape/color predicted from CLIP img_emb)
    --> GCNN (3 nodes) -> CA2: CA(CA1_out queries node_feats)
    --> Classifier head -> softmax

- CLIP encoder frozen by default.
- ResNet removed entirely.
- DataLoader uses spawn, persistent workers, pin_memory, prefetch_factor.
- Mixed precision (autocast + GradScaler).
- Rarity-based training-only augmentation.
"""

import argparse
import os
import random
import math
import io
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from tqdm import tqdm

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import CLIPProcessor, CLIPModel
import time, datetime

# ---------------------------
# Prompts remain unchanged (defaults)
# ---------------------------
DEFAULT_PROMPTS = [
    "Describe the traffic sign in detail, including any visible text or numbers.",
    "What is the color and geometric shape of the sign and what does it convey (warning, mandatory, prohibition, information)?",
    "Is there an icon or pictogram? Describe the icon (car, truck, pedestrian, arrow, fuel pump, etc.).",
    "Extract any text, numbers or symbols from the sign and list them.",
    "Is this sign an advertisement, a regulatory sign, a warning sign, or an informational sign? If none apply or the image is unreadable/occluded, reply 'unclassifiable'. Keep your answer one word."
]

def default_image_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

# ---------------------------
# Dataset for CLIP features + simple node extraction (Global, Shape, Color)
# ---------------------------
class CropFolderDataset(Dataset):
    """
    Expects folder structure:
        root/class_name/*.jpg

    Returns:
      - CLIP image embedding (global)   : (D,)
      - text prompt embeddings (P, D)   : (P, D)
      - PIL image (for on-the-fly augmentations)
      - label (int)
    """
    def __init__(self,
                 root: str,
                 clip_processor: CLIPProcessor,
                 clip_model: CLIPModel,
                 prompts: List[str],
                 cache_dir: str = None,
                 device: torch.device = torch.device("cpu"),
                 samples_override: List[Tuple[Path,int]] = None):
        self.root = Path(root)
        assert self.root.exists(), f"Data dir {root} does not exist"

        self.class_names = sorted([p.name for p in self.root.iterdir() if p.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}

        # Build sample list
        self.samples = []
        if samples_override:
            for imgp, cls_idx in samples_override:
                p = Path(imgp)
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} and p.exists():
                    self.samples.append((p, int(cls_idx)))
        else:
            for c in self.class_names:
                for imgp in (self.root / c).iterdir():
                    if imgp.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                        self.samples.append((imgp, self.class_to_idx[c]))

        self.clip_processor = clip_processor
        # Keep CLIP model on device for embeddings (dataset currently runs in main process by default)
        self.clip_model = clip_model.to(device)
        self.device = device
        self.prompts = prompts
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Pre-encode prompt text once (and freeze)
        with torch.no_grad():
            text_inputs = self.clip_processor(text=self.prompts, return_tensors="pt", padding=True)
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            text_embs = self.clip_model.get_text_features(**text_inputs)
            text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)
            self.text_embs = text_embs.cpu().numpy()  # (P, D)

    def __len__(self):
        return len(self.samples)

    def _cache_path_for(self, img_path: Path) -> Path:
        safe_name = img_path.with_suffix('').name
        return self.cache_dir / f"{safe_name}.npz" if self.cache_dir else None

    def _get_image_embedding(self, pil_image: Image.Image) -> np.ndarray:
        inputs = self.clip_processor(images=pil_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            img_emb = self.clip_model.get_image_features(**inputs)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        return img_emb.cpu().numpy().flatten()

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        cache_path = self._cache_path_for(img_path)
        if self.cache_dir and cache_path.exists():
            data = np.load(cache_path, allow_pickle=False)
            img_emb = data["img_emb"]
            text_embs = self.text_embs
            pil = Image.open(img_path).convert("RGB")
            return (torch.from_numpy(img_emb).float(),
                    torch.from_numpy(text_embs).float(),
                    pil,
                    label)

        pil = Image.open(img_path).convert("RGB")
        img_emb = self._get_image_embedding(pil)
        if self.cache_dir:
            np.savez_compressed(cache_path, img_emb=img_emb)
        return (torch.from_numpy(img_emb).float(),
                torch.from_numpy(self.text_embs).float(),
                pil,
                label)

# ---------------------------
# Graph Convolution (simple) and GCNN module
# ---------------------------
def normalized_adj(adj: torch.Tensor) -> torch.Tensor:
    device = adj.device
    A = adj.clone()
    deg = A.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg + 1e-8, -0.5)
    D_inv_sqrt = torch.diag(deg_inv_sqrt)
    return D_inv_sqrt @ A @ D_inv_sqrt

class SimpleGraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, H: torch.Tensor, normA: torch.Tensor):
        # H: (B, N, D)
        H_lin = self.lin(H)  # (B, N, D_out)
        H_out = torch.einsum("ij,bjd->bid", normA, H_lin)
        return H_out

class SimpleGCNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = None, dropout: float = 0.1):
        super().__init__()
        if hidden_dim is None:
            h = max(in_dim, 512)
        else:
            h = hidden_dim
        self.conv1 = SimpleGraphConv(in_dim, h)
        self.conv2 = SimpleGraphConv(h, h)
        self.conv3 = SimpleGraphConv(h, in_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, H: torch.Tensor, normA: torch.Tensor):
        x = self.conv1(H, normA)
        x = self.act(x)
        x = self.dropout(x)
        x = self.conv2(x, normA)
        x = self.act(x)
        x = self.dropout(x)
        x = self.conv3(x, normA)
        return x  # (B, N, D)

# ---------------------------
# Classifier head (kept similar)
# ---------------------------
class ClassifierHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = None, dropout: float = 0.2):
        super().__init__()
        if hidden_dim is None:
            h1 = max(2048, input_dim * 2)
            h2 = max(512, input_dim)
            h3 = max(256, input_dim // 2)
        else:
            h1 = hidden_dim
            h2 = max(256, hidden_dim // 2)
            h3 = max(128, hidden_dim // 4)

        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.GELU(),
            nn.LayerNorm(h1),
            nn.Dropout(dropout),

            nn.Linear(h1, h2),
            nn.GELU(),
            nn.LayerNorm(h2),
            nn.Dropout(max(0.1, dropout * 0.7)),

            nn.Linear(h2, h3),
            nn.GELU(),
            nn.LayerNorm(h3),
            nn.Dropout(max(0.05, dropout * 0.5)),

            nn.Linear(h3, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------
# Combined Fusion Model (CLIP CA1 -> GCNN nodes -> CA2 -> classifier)
# ---------------------------
class TriModalFusionClassifier(nn.Module):
    def __init__(self,
                 clip_embed_dim: int,
                 num_prompts: int,
                 num_classes: int,
                 gcnn_hidden: int = None,
                 num_heads: int = 8,
                 dropout: float = 0.2,
                 hidden_dim: int = None,
                 shape_categories: List[str] = None,
                 color_categories: List[str] = None):
        super().__init__()
        self.embed_dim = clip_embed_dim
        self.num_prompts = num_prompts
        self.num_nodes = 3  # Global, Shape, Color

        # CA1: image query over prompt text embeddings
        if clip_embed_dim % num_heads != 0:
            num_heads_ca1 = 1
        else:
            num_heads_ca1 = num_heads
        self.mha_ca1 = nn.MultiheadAttention(embed_dim=clip_embed_dim, num_heads=num_heads_ca1, dropout=dropout, batch_first=False)
        self.ln_ca1 = nn.LayerNorm(clip_embed_dim)
        self.post_ca1 = nn.Sequential(nn.Linear(clip_embed_dim, clip_embed_dim), nn.GELU(), nn.LayerNorm(clip_embed_dim))

        # Small heads to predict shape and color logits from CLIP image embedding
        self.shape_categories = shape_categories or ["circle", "rectangle", "octagon", "triangle"]
        self.color_categories = color_categories or ["red", "blue", "green", "yellow", "white", "black", "other"]
        self.num_shape = len(self.shape_categories)
        self.num_color = len(self.color_categories)
        # heads to predict distribution over categories (take CLIP image embedding as input)
        self.shape_head = nn.Sequential(
            nn.Linear(clip_embed_dim, max(clip_embed_dim // 2, 64)),
            nn.ReLU(),
            nn.Linear(max(clip_embed_dim // 2, 64), self.num_shape)
        )
        self.color_head = nn.Sequential(
            nn.Linear(clip_embed_dim, max(clip_embed_dim // 2, 64)),
            nn.ReLU(),
            nn.Linear(max(clip_embed_dim // 2, 64), self.num_color)
        )
        # embedding tables for each category (learned)
        self.shape_embedding_table = nn.Parameter(torch.randn(self.num_shape, clip_embed_dim) * 0.02)
        self.color_embedding_table = nn.Parameter(torch.randn(self.num_color, clip_embed_dim) * 0.02)

        # GCNN
        self.gcnn = SimpleGCNN(in_dim=clip_embed_dim, hidden_dim=gcnn_hidden, dropout=dropout)

        # CA2: ca1 query over GCNN node sequence
        if clip_embed_dim % num_heads != 0:
            num_heads_ca2 = 1
        else:
            num_heads_ca2 = num_heads
        self.mha_ca2 = nn.MultiheadAttention(embed_dim=clip_embed_dim, num_heads=num_heads_ca2, dropout=dropout, batch_first=False)
        self.ln_ca2 = nn.LayerNorm(clip_embed_dim)
        self.post_ca2 = nn.Sequential(nn.Linear(clip_embed_dim, clip_embed_dim), nn.GELU(), nn.LayerNorm(clip_embed_dim))

        # classifier
        self.classifier = ClassifierHead(clip_embed_dim, num_classes, hidden_dim=hidden_dim, dropout=dropout)

        # adjacency template buffer for 3-node fully-connected graph
        A = torch.ones((self.num_nodes, self.num_nodes), dtype=torch.float32)
        self.register_buffer("adj_template", A)

    def forward(self, img_emb: torch.Tensor, text_embs: torch.Tensor):
        """
        img_emb: (B, D)
        text_embs: (B, P, D)
        """
        B, D = img_emb.shape
        P = text_embs.shape[1]
        device = img_emb.device

        # ---- CA1: CLIP image queries prompt text embeddings ----
        query = img_emb.unsqueeze(0)                       # (1, B, D)
        key = text_embs.permute(1, 0, 2).contiguous()      # (P, B, D)
        value = key
        ca1_out, _ = self.mha_ca1(query=query, key=key, value=value, need_weights=False)  # (1, B, D)
        ca1_out = ca1_out.squeeze(0)  # (B, D)
        ca1_fused = ca1_out + img_emb
        ca1_fused = self.ln_ca1(ca1_fused)
        ca1_fused = self.post_ca1(ca1_fused)  # (B, D)

        # ---- Build Shape & Color node embeddings from CLIP image embedding ----
        shape_logits = self.shape_head(img_emb)  # (B, S)
        color_logits = self.color_head(img_emb)  # (B, C)
        shape_probs = torch.softmax(shape_logits, dim=1)
        color_probs = torch.softmax(color_logits, dim=1)
        shape_emb = torch.matmul(shape_probs, self.shape_embedding_table.to(device))  # (B, D)
        color_emb = torch.matmul(color_probs, self.color_embedding_table.to(device))  # (B, D)

        # Global node: use CLIP img_emb
        global_node = img_emb  # (B, D)
        nodes = torch.stack([global_node, shape_emb, color_emb], dim=1)  # (B, 3, D)

        # ---- GCNN ----
        A = self.adj_template.to(device)
        normA = normalized_adj(A)
        gcnn_node_feats = self.gcnn(nodes, normA)  # (B, 3, D)

        # ---- CA2: ca1_fused queries the node sequence ----
        query2 = ca1_fused.unsqueeze(0)                  # (1, B, D)
        key2 = gcnn_node_feats.permute(1, 0, 2).contiguous()  # (3, B, D)
        val2 = key2
        ca2_out, _ = self.mha_ca2(query=query2, key=key2, value=val2, need_weights=False)  # (1, B, D)
        ca2_out = ca2_out.squeeze(0)  # (B, D)
        ca2_fused = ca2_out + ca1_fused
        ca2_fused = self.ln_ca2(ca2_fused)
        ca2_fused = self.post_ca2(ca2_fused)  # (B, D)

        logits = self.classifier(ca2_fused)  # (B, num_classes)
        return logits, {"shape_logits": shape_logits, "color_logits": color_logits}

# ---------------------------
# collate and evaluate functions
# ---------------------------
def collate_fn(batch):
    # Each item: (img_emb, text_embs, pil_image, label)
    img_embs = torch.stack([b[0] for b in batch], dim=0)          # (B, D)
    text_embs = torch.stack([b[1] for b in batch], dim=0)         # (B, P, D)
    pils = [b[2] for b in batch]
    labels = torch.tensor([b[3] for b in batch], dtype=torch.long)
    return img_embs, text_embs, pils, labels

def evaluate(model, dataloader, clip_model, clip_processor, device, loss_fn):
    model.eval()
    total, correct, running_loss = 0, 0, 0.0
    with torch.no_grad():
        for img_embs, text_embs, pils, labels in dataloader:
            img_embs = img_embs.to(device, non_blocking=True)
            text_embs = text_embs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits, _ = model(img_embs, text_embs)
            loss = loss_fn(logits, labels)
            running_loss += loss.item() * img_embs.shape[0]
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += img_embs.shape[0]
    return running_loss / max(total, 1), correct / max(total, 1)

# ---------------------------
# Focal loss (same as before)
# ---------------------------
def focal_loss_multi(logits, targets, alpha=None, gamma=2.0, reduction="mean"):
    device = logits.device
    num_classes = logits.shape[1]
    logp = torch.nn.functional.log_softmax(logits, dim=1)
    p = torch.exp(logp)
    targets_one_hot = torch.nn.functional.one_hot(targets, num_classes=num_classes).to(device)
    p_t = (p * targets_one_hot).sum(dim=1)
    logp_t = (logp * targets_one_hot).sum(dim=1)
    if alpha is None:
        alpha_t = torch.ones(num_classes, device=device).gather(0, targets)
    else:
        alpha = alpha.to(device)
        alpha_t = alpha.gather(0, targets)
    loss = -alpha_t * (1.0 - p_t) ** gamma * logp_t
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss

# ---------------------------
# Stratified split helper (unchanged)
# ---------------------------
def _gather_samples_from_root(root: Path):
    class_names = sorted([p.name for p in root.iterdir() if p.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    samples = []
    for c in class_names:
        for imgp in (root / c).iterdir():
            if imgp.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                samples.append((imgp, class_to_idx[c]))
    return samples

def stratified_split(samples, val_frac=0.1, seed=42):
    random.seed(seed)
    by_class = {}
    for p, cls in samples:
        by_class.setdefault(cls, []).append(p)
    train_samples, val_samples = [], []
    for cls, plist in by_class.items():
        n = len(plist)
        plist_copy = list(plist)
        random.shuffle(plist_copy)
        k = max(1, int(round(n * val_frac)))
        val_p = plist_copy[:k]
        train_p = plist_copy[k:] or val_p[:1]
        val_samples.extend([(p, cls) for p in val_p])
        train_samples.extend([(p, cls) for p in train_p])
    return train_samples, val_samples

# ---------------------------
# Augmentation utilities & rarity-based schedule (unchanged)
# ---------------------------
def clamp(x, a, b):
    return max(a, min(b, x))

def pil_to_numpy(img: Image.Image) -> np.ndarray:
    return np.array(img).astype(np.float32) / 255.0

def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def apply_photometric(pil: Image.Image):
    enh_b = ImageEnhance.Brightness(pil)
    pil = enh_b.enhance(1.0 + (random.uniform(-0.25, 0.25)))
    enh_c = ImageEnhance.Contrast(pil)
    pil = enh_c.enhance(1.0 + (random.uniform(-0.25, 0.25)))
    enh_s = ImageEnhance.Color(pil)
    pil = enh_s.enhance(1.0 + (random.uniform(-0.25, 0.25)))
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
    q = int(random.uniform(30, 95))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    pil2 = Image.open(buf).convert("RGB")
    return pil2

def apply_noise(pil: Image.Image):
    arr = pil_to_numpy(pil)
    sigma = random.uniform(0.01, 0.06)
    noise = np.random.normal(0, sigma, arr.shape).astype(np.float32)
    arr_noisy = arr + noise
    return numpy_to_pil(arr_noisy)

def apply_blur(pil: Image.Image):
    radius = random.uniform(0.5, 1.8)
    pil_blur = pil.filter(ImageFilter.GaussianBlur(radius=radius))
    return pil_blur

def apply_small_rotation(pil: Image.Image):
    angle = random.uniform(-5.0, 5.0)
    return pil.rotate(angle, resample=Image.BICUBIC, expand=False)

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

# ---------------------------
# Main training routine
# ---------------------------
def main(args):


    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print("NUM_GPUS_AVAILABLE:", num_gpus, flush=True)
    else:
        print("NO_GPU_FOUND", flush=True)

    t_start = time.time()
    print("TRAIN_RUN_START_UTC:", datetime.datetime.utcnow().isoformat(), "ts:", t_start, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    print("Using device:", device)

    prompts = args.prompts if args.prompts else DEFAULT_PROMPTS

    print("Loading CLIP model:", args.clip_model)
    clip_model = CLIPModel.from_pretrained(args.clip_model)
    clip_processor = CLIPProcessor.from_pretrained(args.clip_model)
    # freeze CLIP backbone by default
    for p in clip_model.parameters():
        p.requires_grad = False

    # Create datasets (with stratified split if needed)
    if Path(args.val_dir).resolve() == Path(args.data_dir).resolve():
        print("val-dir == data-dir detected. Performing stratified 10% split.")
        all_samples = _gather_samples_from_root(Path(args.data_dir))
        train_samples, val_samples = stratified_split(all_samples)
        train_dataset = CropFolderDataset(args.data_dir, clip_processor, clip_model, prompts, args.cache_dir, device, train_samples)
        val_dataset = CropFolderDataset(args.data_dir, clip_processor, clip_model, prompts, args.cache_dir, device, val_samples)
    else:
        train_dataset = CropFolderDataset(args.data_dir, clip_processor, clip_model, prompts, args.cache_dir, device)
        val_dataset = CropFolderDataset(args.val_dir, clip_processor, clip_model, prompts, args.cache_dir, device)

    num_classes = len(train_dataset.class_names)
    print(f"Found {len(train_dataset)} train samples, {len(val_dataset)} val samples, {num_classes} classes")

    # compute alpha weights for focal loss
    freq = np.zeros(num_classes, dtype=np.int64)
    for _, cls in train_dataset.samples:
        freq[cls] += 1
    freq = np.maximum(freq, 1)
    alpha_np = 1.0 / np.sqrt(freq.astype(np.float32))
    alpha_np = alpha_np * (num_classes / np.sum(alpha_np))
    alpha_tensor = torch.tensor(alpha_np, dtype=torch.float32).to(device)

    # ---- Build rarity-based per-class augmentation probabilities ----
    class_counts = freq.copy()
    max_count = int(class_counts.max())
    if max_count < 1:
        max_count = 1
    denom = math.log(1.0 + max_count)
    p_base = float(args.aug_p_base)
    p_scale = float(args.aug_p_scale)
    class_p_base = []
    for c in class_counts:
        r = 1.0 - (math.log(1.0 + float(c)) / denom)
        p_class = clamp(p_base + p_scale * r, 0.05, 0.95)
        class_p_base.append(p_class)
    print("Per-class augmentation base probabilities computed. Example (first 10):", class_p_base[:10])

    # determine embedding dims using CLIP sample
    sample_img_emb, sample_text_embs, _, _ = train_dataset[0]
    img_embed_dim = sample_img_emb.shape[0]
    text_seq_len = sample_text_embs.shape[0]
    print("Embedding dimension:", img_embed_dim, "text prompt seq length:", text_seq_len)

    # Build model
    model = TriModalFusionClassifier(
        clip_embed_dim=img_embed_dim,
        num_prompts=text_seq_len,
        num_classes=num_classes,
        gcnn_hidden=args.gcnn_hidden,
        num_heads=min(8, max(1, img_embed_dim // 64)),
        dropout=args.dropout,
        hidden_dim=args.hidden_dim,
        shape_categories=args.shape_categories.split(",") if args.shape_categories else None,
        color_categories=args.color_categories.split(",") if args.color_categories else None
    ).to(device)

    # Only train fusion parts (CLIP frozen)
    trainable_params = [p for n,p in model.named_parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # Dataloader with requested flags
    dl_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True if device.type == "cuda" else False,
        persistent_workers=True if args.num_workers > 0 else False,
        prefetch_factor=args.prefetch_factor,
        multiprocessing_context="spawn"
    )
    train_loader = DataLoader(train_dataset, **dl_kwargs)
    # validation loader (no shuffle)
    val_dl_kwargs = dict(dl_kwargs)
    val_dl_kwargs.update(dict(shuffle=False))
    val_loader = DataLoader(val_dataset, **val_dl_kwargs)

    loss_fn = lambda logits, targets: focal_loss_multi(logits, targets, alpha=alpha_tensor, gamma=args.focal_gamma)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for img_embs, text_embs, pils, labels in pbar:
            # ----------------------------
            # TRAINING-TIME AUGMENTATIONS (per rarity-based policy)
            # ----------------------------
            augmented_pils = []
            for i, pil in enumerate(pils):
                cls = int(labels[i].item())  # class index
                p_class = class_p_base[cls]
                pil_aug = pil
                for family, info in AUGMENTATION_FAMILIES.items():
                    type_weight = info["type_weight"]
                    fn = info["fn"]
                    p_for_aug = clamp(p_class * type_weight, 0.05, 0.95)
                    if random.random() < p_for_aug:
                        try:
                            pil_aug = fn(pil_aug)
                        except Exception:
                            pass
                augmented_pils.append(pil_aug)

            # NOTE: CLIP image embeddings are taken from dataset (cached or computed on original)
            # We keep the same behavior as before: augmentations do not recompute CLIP embeddings here.

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                img_embs = img_embs.to(device, non_blocking=True)
                text_embs = text_embs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits, aux = model(img_embs, text_embs)
                loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            if device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * img_embs.shape[0]
            pbar.set_postfix(loss=running_loss / (len(train_dataset)))

        train_loss = running_loss / len(train_dataset)
        val_loss, val_acc = evaluate(model, val_loader, clip_model, clip_processor, device, loss_fn)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(args.output_dir, exist_ok=True)
            save_obj = {
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "prompts": prompts,
                "clip_model": args.clip_model,
                "shape_categories": model.shape_categories,
                "color_categories": model.color_categories
            }
            torch.save(save_obj, os.path.join(args.output_dir, "best_classifier.pth"))
            print(f"Saved best model (val_acc={val_acc:.4f})")

    print("Training complete. Best val acc:", best_val_acc)
    t_end = time.time()
    print("TRAIN_RUN_END_UTC:", datetime.datetime.utcnow().isoformat(), "ts:", t_end, flush=True)
    print("TRAIN_ELAPSED_SECONDS:", t_end - t_start, flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="dataset/fold-0/train")
    parser.add_argument("--val-dir", type=str, default="dataset/fold-0/train")
    parser.add_argument("--output-dir", type=str, default="output-classifier")
    parser.add_argument("--clip-model", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    parser.add_argument("--cache-dir", type=str, default="cache-classifier")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--gcnn-hidden", type=int, default=None)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--shape-categories", type=str, default=None, help="Comma-separated shape categories (default circle,rectangle,octagon,triangle)")
    parser.add_argument("--color-categories", type=str, default=None, help="Comma-separated color categories (default red,blue,green,yellow,white,black,other)")
    parser.add_argument("--aug-p-base", type=float, default=0.15, help="Base augmentation probability p_base")
    parser.add_argument("--aug-p-scale", type=float, default=0.75, help="Augmentation scale p_scale applied to rarity score r")
    args = parser.parse_args()
    main(args)
