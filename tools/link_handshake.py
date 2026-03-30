import os
import sys

def verify_wandb():
    try:
        import wandb
        print("[OK] wandb module is installed.")
        api_key = os.environ.get("WANDB_API_KEY")
        if not api_key:
            print("[WARN] WANDB_API_KEY not found in environment.")
        else:
            print("[INFO] WANDB_API_KEY found. Attempting login...")
            wandb.login(key=api_key)
            print("[OK] Weights & Biases login successful.")
    except ImportError:
        print("[FAIL] wandb module is missing. Run: pip install wandb")
    except Exception as e:
        print(f"[FAIL] wandb login failed: {e}")

def verify_nuscenes():
    try:
        from nuscenes.nuscenes import NuScenes
        print("[OK] nuscenes-devkit is installed.")
        # Note: We do not instantiate NuScenes here because it requires the dataset to be downloaded locally
        # e.g., nusc = NuScenes(version='v1.0-mini', dataroot='/data/sets/nuscenes', verbose=True)
        print("[INFO] Ready to load nuScenes data once the dataset is mounted/downloaded.")
    except ImportError:
        print("[FAIL] nuscenes-devkit module is missing. Run: pip install nuscenes-devkit")

def verify_mmdet3d():
    try:
        import mmdet3d
        print(f"[OK] mmdet3d is installed. Version: {mmdet3d.__version__}")
    except ImportError:
        print("[FAIL] mmdet-3d module is missing. (This is expected locally if deferring installation to Colab/Kaggle).")
    except Exception as e:
        print(f"[FAIL] mmdet3d validation failed: {e}")

if __name__ == "__main__":
    print("=== Phase 2: Link Verification Handshake ===")
    
    try:
        from dotenv import load_dotenv
        load_dotenv()
        print("[OK] dotenv loaded.")
    except ImportError:
        print("[WARN] python-dotenv is missing. Skipping local .env load.")

    verify_wandb()
    verify_nuscenes()
    verify_mmdet3d()
    print("=== Handshake Complete ===")
