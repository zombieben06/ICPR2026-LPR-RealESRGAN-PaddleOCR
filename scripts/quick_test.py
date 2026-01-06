"""
Quick test script - Test pipeline on small subset
"""
import sys
sys.path.append('..')

from config import DATA_ROOT, MODEL_CONFIG
from data.loader import ICPR26DataLoader
from models.baseline import BaselinePipeline
from utils.evaluation import calculate_accuracy, print_metrics
from tqdm import tqdm


def quick_test(n_tracks: int = 10, use_realesrgan: bool = False):
    """
    Quick test on first n tracks
    
    Args:
        n_tracks: Number of tracks to test
        use_realesrgan: Use Real-ESRGAN for SR
    """
    print("="*80)
    print(f"QUICK TEST: {n_tracks} tracks")
    print("="*80)
    
    # Load data
    print("\n[1/3] Loading data...")
    loader = ICPR26DataLoader(DATA_ROOT, verbose=True)
    
    if len(loader.tracks) < n_tracks:
        n_tracks = len(loader.tracks)
        print(f"⚠ Only {n_tracks} tracks available")
    
    test_tracks = loader.tracks[:n_tracks]
    
    # Initialize pipeline
    print("\n[2/3] Initializing pipeline...")
    pipeline = BaselinePipeline(
        use_realesrgan=use_realesrgan,
        ocr_engine=MODEL_CONFIG['ocr_engine'],
        use_gpu=MODEL_CONFIG['ocr_use_gpu'],
        verbose=True
    )
    
    if pipeline.ocr is None:
        print("\n✗ ERROR: OCR not available!")
        print("  Please install PaddleOCR:")
        print("    pip install paddleocr paddlepaddle-gpu")
        return None
    
    # Run predictions
    print(f"\n[3/3] Running predictions on {n_tracks} tracks...")
    predictions = []
    ground_truths = []
    track_ids = []
    
    for track_path in tqdm(test_tracks, desc="Processing"):
        track_data = loader.load_track(track_path)
        
        # Predict
        pred = pipeline.process_track(track_data['lr_frames'])
        predictions.append(pred)
        
        # Ground truth
        gt = loader.get_ground_truth(track_data)
        ground_truths.append(gt)
        
        # Track ID
        track_ids.append(track_data['track_id'])
        
        # Print result
        status = "✓" if pred == gt else "✗"
        print(f"{status} {track_data['track_id']}: {pred:15s} | GT: {gt}")
    
    # Calculate metrics
    metrics = calculate_accuracy(predictions, ground_truths)
    print_metrics(metrics, "QUICK TEST RESULTS")
    
    # Warnings
    if metrics['empty_predictions'] == n_tracks:
        print("\n⚠ WARNING: All predictions are empty!")
        print("  Possible issues:")
        print("  1. OCR not working properly")
        print("  2. Images too low quality")
        print("  3. Preprocessing parameters need tuning")
    elif metrics['exact_match_accuracy'] == 0:
        print("\n⚠ WARNING: No exact matches!")
        print("  Consider:")
        print("  1. Adjusting preprocessing parameters")
        print("  2. Trying different OCR engine")
        print("  3. Using Real-ESRGAN for better SR")
    elif metrics['exact_match_accuracy'] > 0.3:
        print("\n✓ Good results! Ready for full training")
        print("  Run: python scripts/train.py")
    
    return metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Quick test on subset')
    parser.add_argument('--n_tracks', type=int, default=10,
                       help='Number of tracks to test')
    parser.add_argument('--use_realesrgan', action='store_true',
                       help='Use Real-ESRGAN for SR')
    
    args = parser.parse_args()
    
    metrics = quick_test(
        n_tracks=args.n_tracks,
        use_realesrgan=args.use_realesrgan
    )
    
    if metrics:
        print("\n✓ Quick test completed!")
    else:
        print("\n✗ Quick test failed")