import os
import sys

# Ensure the root directory is on the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.optim as optim

try:
    import wandb
except ImportError:
    pass

from tools.model import TemporalBEVNet
from tools.metrics import SafetyFirstLoss, compute_distance_weighted_iou

def train_one_epoch(model, dataloader, optimizer, criterion, epoch, use_wandb=False):
    model.train()
    total_loss = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    for batch_idx, batch in enumerate(dataloader):
        imgs = batch["camera_streams"].to(device)
        prev_imgs = batch["temporal_context"].to(device)
        calibs = batch["calibration"]
        gt_occupancy = batch["gt_occupancy"].to(device)
        
        optimizer.zero_grad()
        # Enforcing Inference Constraints & Temporal Context
        heatmap, binary_grid = model(imgs, prev_imgs, calibs)
        
        # Calculate Error against Flattened LiDAR Ground Truth, applying 3x Near-Field penalty
        loss = criterion(heatmap, gt_occupancy)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if batch_idx % 10 == 0:
            metrics = compute_distance_weighted_iou(binary_grid, gt_occupancy)
            print(f"[Epoch {epoch}] Batch {batch_idx} | Loss: {loss.item():.4f} | Overall mIoU: {metrics['overall_mIoU']} | Near-Field: {metrics['0-10m']}")
            
            if use_wandb:
                wandb.log({
                    "train/loss": loss.item(),
                    "train/mIoU": metrics["overall_mIoU"],
                    "train/near_iou": metrics["0-10m"],
                    "train/mid_iou": metrics["10-20m"]
                })
                
    return total_loss / len(dataloader)

if __name__ == "__main__":
    print("=== Phase 5: Trigger - Live Training Pipeline Activation ===")
    import sys
    
    try:
        from nuscenes.nuscenes import NuScenes
        from tools.data_loader import NuScenesOccupancyDataset
    except ModuleNotFoundError:
        print("[FATAL] Missing NuScenes libraries. Run: pip install nuscenes-devkit")
        sys.exit(1)
        
    from torch.utils.data import DataLoader

    # Setting dataroot to Colab's local fast storage where we will extract the .tgz
    dataroot = '/content/dataset' 
    
    print(f"[INFO] Attempting to find dataset inside {dataroot} ...")
    
    try:
        # Looking for the mini db
        nusc = NuScenes(version='v1.0-mini', dataroot=dataroot, verbose=True)
    except Exception as e:
        print(f"[WARN] Failed to load NuScenes from {dataroot}.")
        print(f"Error: {e}")
        print("-> Make sure the dataset shortcut is placed in your ROOT 'My Drive'!")
        print("-> Change the 'dataroot' variable at the bottom of tools/train.py if it is nested deeper.")
        sys.exit(1)

    print("[INFO] Building Aggressive Multi-View DataLoader...")
    dataset = NuScenesOccupancyDataset(nusc, is_train=True, use_temporal=True)
    
    if len(dataset) == 0:
        print("[FATAL] Dataset is empty. Make sure your nuScenes V1.0-mini folder structure is valid.")
        sys.exit(1)
        
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, pin_memory=True)

    print("[INFO] Constructing Native T-1 TemporalBEVNet & Safety-First Loss...")
    model = TemporalBEVNet()
    criterion = SafetyFirstLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # Initialize Weights & Biases before logging
    try:
        import wandb
        wandb.init(project="nuscenes-bev-occupancy", name="A.N.T.-Architecture-Run")
    except Exception as e:
        print("[WARN] wandb initialization failed. Logging will be bypassed if not authenticated.")

    print(f"[START] Kicking off Training Grid for {len(dataset)} samples...")
    for epoch in range(1, 4):
        avg_loss = train_one_epoch(model, dataloader, optimizer, criterion, epoch, use_wandb=True)
        print(f"=== Epoch {epoch} Complete | Avg Loss: {avg_loss:.4f} ===")

