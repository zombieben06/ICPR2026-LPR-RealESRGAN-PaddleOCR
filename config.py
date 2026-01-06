"""
Configuration file for ICPR 2026 LPR project
"""
import os
from pathlib import Path

# ==================== Data Paths ====================
DATA_ROOT = "dataset/train/Scenario-B/Brazilian"

# Create directories if they don't exist
WEIGHTS_DIR = Path("weights")
RESULTS_DIR = Path("results")
LOGS_DIR = Path("logs")

for dir_path in [WEIGHTS_DIR, RESULTS_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)


# ==================== Model Configuration ====================
MODEL_CONFIG = {
    # Super-Resolution
    'use_realesrgan': False,
    'sr_model_path': WEIGHTS_DIR / 'RealESRGAN_x4plus.pth',
    'sr_scale': 4,
    
    # OCR
    'ocr_engine': 'paddleocr',  # 'paddleocr' or 'easyocr'
    'ocr_use_gpu': False,
    'ocr_lang': 'en',
    'ocr_use_angle_cls': True,
    
    # Preprocessing
    'denoise_h': 15,
    'denoise_template_window_size': 7,
    'denoise_search_window_size': 21,
    'clahe_clip_limit': 4.0,
    'clahe_tile_grid_size': (8, 8),
    'use_sharping': True,
    'sharpen_amount': 1.5
}


# ==================== Training Configuration ====================
TRAIN_CONFIG = {
    'batch_size': 1,  # Process one track at a time
    'num_workers': 4,
    'log_interval': 10,  # Log every N tracks
    'save_predictions': True,
}


# ==================== Fusion Strategy ====================
FUSION_CONFIG = {
    'strategy': 'highest_confidence',  # 'highest_confidence', 'character_voting', 'weighted_voting'
    'min_confidence_threshold': 0.5,
}


# ==================== Evaluation ====================
EVAL_CONFIG = {
    'metrics': ['exact_match', 'character_accuracy'],
    'save_results_csv': True,
    'results_filename': RESULTS_DIR / 'baseline_results.csv',
}


# ==================== Visualization ====================
VIS_CONFIG = {
    'save_visualizations': False,
    'num_samples_to_visualize': 10,
    'visualization_dir': RESULTS_DIR / 'visualizations',
}

if VIS_CONFIG['save_visualizations']:
    VIS_CONFIG['visualization_dir'].mkdir(exist_ok=True)


# ==================== Logging ====================
LOGGING_CONFIG = {
    'log_file': LOGS_DIR / 'experiment.log',
    'log_level': 'INFO',  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
}


# ==================== Real-ESRGAN Download URL ====================
REALESRGAN_MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"


# ==================== Validation ====================
def validate_config():
    """Validate configuration settings"""
    # Check data path exists
    if not Path(DATA_ROOT).exists():
        print(f"⚠ WARNING: Data path does not exist: {DATA_ROOT}")
        print("  Please update DATA_ROOT in config.py")
        return False
    
    # Check Real-ESRGAN weights if enabled
    if MODEL_CONFIG['use_realesrgan']:
        if not MODEL_CONFIG['sr_model_path'].exists():
            print(f"⚠ WARNING: Real-ESRGAN weights not found: {MODEL_CONFIG['sr_model_path']}")
            print("  Run: python scripts/download_weights.py")
            return False
    
    return True


if __name__ == "__main__":
    print("="*80)
    print("Configuration Validation")
    print("="*80)
    
    print(f"\nData Root: {DATA_ROOT}")
    print(f"Weights Dir: {WEIGHTS_DIR}")
    print(f"Results Dir: {RESULTS_DIR}")
    
    if validate_config():
        print("\n✓ Configuration is valid")
    else:
        print("\n✗ Configuration has issues")