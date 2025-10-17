import argparse
import math
import os
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision import utils as vutils
from tqdm import tqdm


# ----------------------------------------------------------------------------
# Data Utils: Stochastic Binarization
# 数据工具：随机二值化
# ----------------------------------------------------------------------------
class StochasticBinarize:
    """
    Applies stochastic binarization to a tensor.
    对张量进行随机二值化。
    """
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        # Input tensor is expected to be in [0, 1].
        # The output is a Bernoulli sample from the input probabilities.
        # 输入张量的值域应为[0,1]。输出是基于输入概率的伯努利采样。
        return torch.bernoulli(tensor)


# ----------------------------------------------------------------------------
# MADE Components (Masked Autoencoder for Distribution Estimation)
# MADE 组件
# ----------------------------------------------------------------------------
class MaskedLinear(nn.Linear):
    """
    A linear layer with a static binary mask.
    带静态二值掩码的线性层。
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias)
        self.register_buffer("mask", torch.ones(out_features, in_features))

    def set_mask(self, mask: torch.Tensor) -> None:
        """Sets the mask for this layer."""
        self.mask.data.copy_(mask)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight * self.mask, self.bias)


class MADE(nn.Module):
    """
    Implementation of MADE: Masked Autoencoder for Distribution Estimation.
    MADE 的实现：一种用于密度估计的自回归模型。
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        natural_ordering: bool = True,
        activation: str = "relu",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.natural_ordering = natural_ordering

        layers: List[nn.Module] = []
        hs = [input_dim] + hidden_dims + [input_dim]
        for h0, h1 in zip(hs, hs[1:]):
            layers.append(MaskedLinear(h0, h1))
            if h1 != input_dim:
                if activation == "relu":
                    layers.append(nn.ReLU())
                elif activation == "gelu":
                    layers.append(nn.GELU())
                else:
                    layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

        self.seed = 0
        self.update_masks()

    def update_masks(self) -> None:
        if self.natural_ordering:
            degrees = [torch.arange(1, self.input_dim + 1)]
        else:
            g = torch.Generator().manual_seed(self.seed)
            degrees = [torch.randperm(self.input_dim, generator=g) + 1]

        g = torch.Generator().manual_seed(self.seed + 123)
        for h in self.hidden_dims:
            d = torch.randint(1, self.input_dim, (h,), generator=g)
            degrees.append(d)
        degrees.append(degrees[0])

        layer_idx = 0
        prev_deg = degrees[0]
        for module in self.net:
            if isinstance(module, MaskedLinear):
                next_deg = degrees[layer_idx + 1]
                mask = (next_deg[:, None] >= prev_deg[None, :]).float()
                module.set_mask(mask)
                prev_deg = next_deg
                layer_idx += 1
        self.seed = (self.seed + 1) % 1000000

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ----------------------------------------------------------------------------
# Training / Sampling / Evaluation
# 训练 / 采样 / 评估
# ----------------------------------------------------------------------------
@dataclass
class Config:
    """Configuration object for the experiment."""
    data_dir: str
    out_dir: str
    batch_size: int
    lr: float
    epochs: int
    hidden_dims: List[int]
    device: str
    num_workers: int
    seed: int
    img_size: Tuple[int, int]
    patience: int


def get_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader]:
    """Creates and returns the train and test DataLoaders."""
    transform = transforms.Compose([transforms.ToTensor(), StochasticBinarize()])
    train_set = datasets.MNIST(root=cfg.data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=cfg.data_dir, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    return train_loader, test_loader


def train_epoch(model: MADE, loader: DataLoader, optimizer: torch.optim.Optimizer, device: str) -> Tuple[float, float]:
    """Performs one epoch of training."""
    model.train()
    total_loss, total_bpd, num_batches = 0.0, 0.0, 0
    for x, _ in tqdm(loader, desc="train", leave=False):
        x = x.to(device).view(x.size(0), -1)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, x, reduction="mean")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            bpd = loss / math.log(2)
        total_loss += loss.item()
        total_bpd += bpd.item()
        num_batches += 1
    return total_loss / num_batches, total_bpd / num_batches


def eval_epoch(model: MADE, loader: DataLoader, device: str) -> Tuple[float, float]:
    """Performs one epoch of evaluation on the validation set."""
    model.eval()
    total_loss, total_bpd, num_batches = 0.0, 0.0, 0
    with torch.no_grad():
        for x, _ in tqdm(loader, desc="eval", leave=False):
            x = x.to(device).view(x.size(0), -1)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, x, reduction="mean")
            bpd = loss / math.log(2)
            total_loss += loss.item()
            total_bpd += bpd.item()
            num_batches += 1
    return total_loss / num_batches, total_bpd / num_batches


def sample_and_return_grid(model: MADE, num_samples: int, device: str, img_hw: Tuple[int, int]) -> torch.Tensor:
    """
    Generates new samples from the model and returns them as a single tensor.
    从模型中生成新样本并作为一个张量返回。
    """
    model.eval()
    D = model.input_dim
    x = torch.zeros(num_samples, D, device=device)
    with torch.no_grad():
        for d in tqdm(range(D), desc="sampling grid"):
            logits = model(x)
            probs = torch.sigmoid(logits[:, d])
            x[:, d] = torch.bernoulli(probs)
    images = x.view(num_samples, 1, img_hw[0], img_hw[1])
    return images


# =================================================================== #
# --- 【代码修改】: 新增函数用于生成并保存独立的图片 ---
# --- [CODE CHANGE]: New function to generate and save individual images ---
# =================================================================== #
def sample_and_save_individually(model: MADE, num_samples: int, device: str, img_hw: Tuple[int, int], save_dir: str):
    """
    Generates new samples and saves each one as a separate PNG file.
    生成新样本并将每个样本保存为独立的PNG文件。
    """
    model.eval()
    D = model.input_dim
    os.makedirs(save_dir, exist_ok=True) # Ensure the save directory exists

    with torch.no_grad():
        for i in tqdm(range(num_samples), desc="sampling individually"):
            # Generate one sample at a time
            x = torch.zeros(1, D, device=device)
            for d in range(D):
                logits = model(x)
                probs = torch.sigmoid(logits[:, d])
                x[:, d] = torch.bernoulli(probs)
            
            # Reshape and save the single image
            image = x.view(1, 1, img_hw[0], img_hw[1])
            save_path = os.path.join(save_dir, f"sample_{i+1}.png")
            vutils.save_image(image, save_path)


def save_grid(images: torch.Tensor, path: str, nrow: int = 10) -> None:
    """Saves a grid of images to a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vutils.save_image(images, path, nrow=nrow, padding=2, normalize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a MADE model on MNIST.")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory for MNIST data.")
    parser.add_argument("--out_dir", type=str, default="./made_results", help="Directory to save outputs.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for training.")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum number of epochs to train.")
    parser.add_argument("--patience", type=int, default=10, help="Patience for early stopping.")
    parser.add_argument("--hidden", type=str, default="512,512,512", help="Comma-separated hidden layer sizes.")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA training.")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of workers for DataLoader.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--img_size", type=str, default="28,28", help="Image size (H,W).")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if (not args.no_cuda and torch.cuda.is_available()) else "cpu"
    print(f"Using device: {device}")

    hidden_dims = [int(h) for h in args.hidden.split(",") if h.strip()]
    H, W = [int(x) for x in args.img_size.split(",")]
    D = H * W

    cfg = Config(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        hidden_dims=hidden_dims,
        device=device,
        num_workers=args.num_workers,
        seed=args.seed,
        img_size=(H, W),
        patience=args.patience,
    )
    
    os.makedirs(os.path.join(cfg.out_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(cfg.out_dir, "samples"), exist_ok=True)

    train_loader, test_loader = get_dataloaders(cfg)
    model = MADE(input_dim=D, hidden_dims=cfg.hidden_dims).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    val_bpd_history = []
    progress_samples = []
    progress_epochs = np.linspace(1, cfg.epochs, 5, dtype=int)
    print(f"Will capture samples for 'generation progress' grid at epochs: {progress_epochs}")

    best_val_bpd = float("inf")
    epochs_no_improve = 0
    best_epoch = 0

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_bpd = train_epoch(model, train_loader, optimizer, cfg.device)
        val_loss, val_bpd = eval_epoch(model, test_loader, cfg.device)
        print(f"Epoch {epoch}/{cfg.epochs}: train_bpd={train_bpd:.4f} | val_bpd={val_bpd:.4f}")
        
        val_bpd_history.append(val_bpd)
        scheduler.step(val_bpd)

        if epoch in progress_epochs:
            print(f"  -> Capturing samples for progress grid at epoch {epoch}...")
            samples_for_grid = sample_and_return_grid(model, 4, cfg.device, cfg.img_size)
            progress_samples.append(samples_for_grid)

        if val_bpd < best_val_bpd:
            best_val_bpd = val_bpd
            best_epoch = epoch
            epochs_no_improve = 0
            print(f"  -> New best validation BPD: {best_val_bpd:.4f}. Saving model...")
            torch.save(model.state_dict(), os.path.join(cfg.out_dir, "checkpoints", "made_best.pt"))
        else:
            epochs_no_improve += 1
            print(f"  -> No improvement in validation BPD for {epochs_no_improve} epoch(s).")

        if epochs_no_improve >= cfg.patience:
            print(f"\nEarly stopping triggered after {cfg.patience} epochs with no improvement.")
            print(f"The best model was saved from epoch {best_epoch} with val_bpd: {best_val_bpd:.4f}")
            break

    print("\nTraining finished. Loading best model for final analysis.")
    best_model_path = os.path.join(cfg.out_dir, "checkpoints", "made_best.pt")
    if not os.path.exists(best_model_path):
        print(f"Error: Best model checkpoint not found at {best_model_path}. Exiting.")
        return
        
    model.load_state_dict(torch.load(best_model_path))

    print("-> Generating and saving loss curve...")
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(val_bpd_history) + 1), val_bpd_history, marker='o', linestyle='-')
    plt.title(f"MADE Validation BPD Curve (Best BPD: {best_val_bpd:.4f} at Epoch {best_epoch})")
    plt.xlabel("Epoch")
    plt.ylabel("Bits Per Dimension (BPD)")
    plt.grid(True)
    plt.savefig(os.path.join(cfg.out_dir, "loss_curve.png"))
    plt.close()
    print(f"   Saved to: {os.path.join(cfg.out_dir, 'loss_curve.png')}")

    if progress_samples:
        print("-> Generating and saving generation progress grid...")
        final_grid_tensor = torch.cat(progress_samples, dim=0)
        progress_path = os.path.join(cfg.out_dir, "samples", "generation_progress.png")
        save_grid(final_grid_tensor, progress_path, nrow=4)
        print(f"   Saved to: {progress_path}")

    print("-> Generating and saving final comparison grid (Real vs. Generated)...")
    num_comparison_samples = 32
    generated_images = sample_and_return_grid(model, num_comparison_samples, cfg.device, cfg.img_size)
    
    real_images, _ = next(iter(test_loader))
    real_images = real_images[:num_comparison_samples]

    comparison_tensor = torch.empty(2 * num_comparison_samples, 1, H, W, device="cpu")
    comparison_tensor[0::2] = real_images
    comparison_tensor[1::2] = generated_images.cpu()
    
    comparison_path = os.path.join(cfg.out_dir, "samples", "comparison_real_vs_generated.png")
    save_grid(comparison_tensor, comparison_path, nrow=8)
    print(f"   Saved to: {comparison_path}")
    print("   In the comparison grid, columns are arranged as [Real, Generated, Real, Generated, ...]")
    
    # =================================================================== #
    # --- 【代码修改】: 调用新函数来生成10张独立的PNG图片 ---
    # --- [CODE CHANGE]: Call the new function to generate 10 individual PNGs ---
    # =================================================================== #
    print("-> Generating 10 final samples as individual PNG files...")
    num_final_samples = 10
    individual_save_dir = os.path.join(cfg.out_dir, "individual_samples")
    sample_and_save_individually(model, num_final_samples, cfg.device, cfg.img_size, individual_save_dir)
    print(f"   Saved 10 individual samples to: {individual_save_dir}")

    print("\nAll tasks complete.")


if __name__ == "__main__":
    main()