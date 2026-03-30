import torch
import torch.nn as nn
import json
import os

class SafetyFirstLoss(nn.Module):
    """
    Implements the Safety-First Constraint behavioral rule.
    False Negatives in the Near-Field (0-15m) are penalized 3x more than Far-Field.
    Input resolution: 200x200
    Ego position is at (100, 100).
    Map scale: e.g. 0.5m/pixel. 15m radius = 30 pixels.
    """
    def __init__(self, ego_center=(100, 100), near_field_radius=30, penalty_multiplier=3.0):
        super(SafetyFirstLoss, self).__init__()
        self.bce_loss = nn.BCELoss(reduction='none')
        self.ego_center = ego_center
        self.radius = near_field_radius
        self.penalty = penalty_multiplier

        # Generate distance grid
        y = torch.arange(200, dtype=torch.float32) - self.ego_center[0]
        x = torch.arange(200, dtype=torch.float32) - self.ego_center[1]
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        self.distance_mask = torch.sqrt(yy**2 + xx**2)
        
    def forward(self, pred, target):
        """
        pred: (B, 1, 200, 200) - Sigmoid outputs [0.0 to 1.0]
        target: (B, 1, 200, 200) - Binary GT [0.0 or 1.0]
        """
        device = pred.device
        dist = self.distance_mask.to(device).unsqueeze(0).unsqueeze(0)
        
        # Base BCE
        base_loss = self.bce_loss(pred, target)
        
        # False Negatives: Target is 1, but Prediction is low.
        # We can weigh the loss pixel-wise: Target * (1 - Pred) determines false negative severity implicitly in BCE, 
        # but to explicitly boost the gradient when Target=1, we can create a custom weight mask.
        weight = torch.ones_like(base_loss)
        
        # Identify Near-Field Mask
        near_field = (dist <= self.radius)
        
        # Identify True Positive / False Negative pixels (Where Target == 1)
        # We apply the 3x penalty only when Target == 1 (meaning an object is there, so we penalize missing it)
        penalty_mask = near_field & (target == 1.0)
        
        # Apply the explicit 3x penalty
        weight[penalty_mask] *= self.penalty
        
        return (base_loss * weight).mean()

def compute_distance_weighted_iou(pred_binary, target_binary, ego_center=(100, 100), resolution=0.5):
    """
    Calculates mIoU broken down by radial distance: 0-10m, 10-20m, 20-50m.
    resolution: meters per pixel
    """
    y = torch.arange(200, dtype=torch.float32) - ego_center[0]
    x = torch.arange(200, dtype=torch.float32) - ego_center[1]
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    dist_m = torch.sqrt(yy**2 + xx**2) * resolution
    
    zones = {
        "0-10m": (dist_m <= 10),
        "10-20m": (dist_m > 10) & (dist_m <= 20),
        "20-50m": (dist_m > 20) & (dist_m <= 50)
    }
    
    report = {}
    total_inter = 0
    total_union = 0
    
    # Flatten arrays
    pred = pred_binary.bool()
    target = target_binary.bool()
    
    for zone_name, mask_2d in zones.items():
        mask = mask_2d.bool()
        p = pred[0, 0, mask]
        t = target[0, 0, mask]
        
        inter = (p & t).sum().float()
        union = (p | t).sum().float()
        
        total_inter += inter
        total_union += union
        
        iou = (inter / (union + 1e-6)).item()
        report[zone_name] = round(iou, 4)
        
    overall_iou = (total_inter / (total_union + 1e-6)).item()
    report["overall_mIoU"] = round(overall_iou, 4)
    
    return report
