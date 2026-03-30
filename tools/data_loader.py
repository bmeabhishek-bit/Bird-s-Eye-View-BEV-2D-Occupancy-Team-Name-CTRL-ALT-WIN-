import os
import torch
import numpy as np
import cv2
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from pyquaternion import Quaternion

class NuScenesOccupancyDataset(Dataset):
    """
    Implements aggressive fetching of 6 multi-view camera streams.
    Translates nuScenes data into the Ego-Vehicle coordinate system.
    Strictly follows the 'Do Not Use LiDAR at Inference' rule, only loading
    images and using offline bounding boxes for the Ground Truth.
    """
    def __init__(self, nusc, is_train=True, use_temporal=True):
        self.nusc = nusc
        self.is_train = is_train
        self.use_temporal = use_temporal
        self.cams = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 
                     'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
        self.samples = self._load_samples()
        
        # Standard Normalization pipeline for PyTorch backbones
        self.transform = transforms.Compose([
            transforms.Resize((450, 800)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def _load_samples(self):
        samples = []
        if not hasattr(self.nusc, 'scene'): return samples # Edge case prevention
        for scene in self.nusc.scene:
            sample_token = scene['first_sample_token']
            while sample_token != '':
                sample = self.nusc.get('sample', sample_token)
                samples.append(sample)
                sample_token = sample['next']
        return samples

    def __len__(self):
        return len(self.samples)

    def _get_gt_occupancy(self, sample):
        # 200x200 Grid, mapped to 50 meter radius
        # Ego Vehicle is dead center (100, 100)
        # PIXELS/METER ratio = 2.0 (200 pixels / 100 meters)
        gt_grid = np.zeros((200, 200), dtype=np.float32)
        
        # Get LiDAR ego-pose to map from Global to Ego frame
        lidar_data = self.nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        ego_pose = self.nusc.get('ego_pose', lidar_data['ego_pose_token'])
        
        # Invert translation for mapping
        ego_tx, ego_ty, _ = ego_pose['translation']
        
        for ann_token in sample['anns']:
            ann = self.nusc.get('sample_annotation', ann_token)
            
            # Rule 5: We only Occupy for vehicles, pedestrians, or barriers
            if 'vehicle' not in ann['category_name'] and 'human' not in ann['category_name']:
                continue
                
            # Box Center in Global Coordinates
            gx, gy, gz = ann['translation']
            
            # Simple Math map Global -> Ego -> Pixel
            # WARNING: True mapping requires full 4x4 matrix inversions. 
            # This is a hackathon-friendly simplified translation rotation mapping.
            dx = gx - ego_tx
            dy = gy - ego_ty
            
            # Rotate dx, dy by inverse ego yaw
            q = Quaternion(ego_pose['rotation'])
            yaw = q.yaw_pitch_roll[0]
            
            # Reverse Rotation matrix
            cos_y = np.cos(-yaw)
            sin_y = np.sin(-yaw)
            ego_x = dx * cos_y - dy * sin_y
            ego_y = dx * sin_y + dy * cos_y
            
            # 1 pixel = 0.5 meters.
            px = 100 + int(ego_y * 2) 
            py = 100 - int(ego_x * 2) 
            
            # If obstacle is within the 200x200 grid (50 meters), draw a bounding box
            if 0 <= px < 200 and 0 <= py < 200:
                cv2.rectangle(gt_grid, (px-3, py-6), (px+3, py+6), color=1.0, thickness=-1)
                
        return torch.tensor(gt_grid).unsqueeze(0) # (1, 200, 200)
        
    def _fetch_camera_tensors(self, sample):
        imgs, intrinsics, extrinsics = [], [], []
        
        for cam in self.cams:
            cam_data = self.nusc.get('sample_data', sample['data'][cam])
            calib = self.nusc.get('calibrated_sensor', cam_data['calibrated_sensor_token'])
            
            intrinsics.append(calib['camera_intrinsic'])
            extrinsics.append(calib['translation'] + calib['rotation'])
            
            # Real World Loading: Grab the actual Image file from disk!
            filepath = os.path.join(self.nusc.dataroot, cam_data['filename'])
            try:
                img = Image.open(filepath).convert('RGB')
                tensor_img = self.transform(img)
            except Exception as e:
                # Prevent crashing on corrupted drives
                tensor_img = torch.zeros(3, 450, 800)
            
            imgs.append(tensor_img)
            
        return torch.stack(imgs), intrinsics, extrinsics

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load Real World Main Cameras T
        imgs, intrinsics, extrinsics = self._fetch_camera_tensors(sample)
        
        # Temporal persistence logic: Fetch actual Real World T-1 cameras
        prev_imgs = torch.zeros_like(imgs)
        if self.use_temporal and sample['prev'] != '':
             prev_sample = self.nusc.get('sample', sample['prev'])
             prev_imgs, _, _ = self._fetch_camera_tensors(prev_sample)

        payload = {
            "camera_streams": imgs,
            "temporal_context": prev_imgs,
            "calibration": {
                "intrinsics": intrinsics, # Placeholder pass
                "extrinsics": extrinsics  # Placeholder pass
            }
        }
        
        if self.is_train:
            # Map ACTUAL ground truth bounding boxes down to the BEV occupancy grid
            gt_occupancy = self._get_gt_occupancy(sample)
            payload["gt_occupancy"] = gt_occupancy
            
        return payload
