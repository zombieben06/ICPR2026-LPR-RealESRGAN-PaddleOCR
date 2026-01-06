"""
Full training/evaluation script
"""
import sys
sys.path.append('..')

import pandas as pd
from pathlib import Path
from tqdm import tqdm

from config import DATA_ROOT, MODEL_CONFIG, EVAL_CONFIG
from data.loader import ICPR26DataLoader
from models.baseline import BaselinePipeline
from utils.evaluation import calculate_accuracy, print_metrics, analyze_errors


def run_full_experiment(use_realesrgan: bool = False,
                       save_results: bool = True):
    """
    Run full baseline experiment on entire dataset
    
    Args:
        use_realesrgan: Use Real-ESRGAN for SR
        save_results: Save results to CSV
        
    Returns:
        results_df, metrics
    """
    print("="*80)
    print("FULL BASELINE EXPERIMENT")
    print("="*80)
    
    # Load data
    print("\n[1/4] Loading data...")
    loader = ICPR26DataLoader(DATA_ROOT, verbose=True)
    all_tracks = loader.tracks
    print(f"✓ Total tracks: {len(all_tracks)}")
    print(f"⚠ This may take 30-60 minutes...\n")
    
    # Initialize pipeline
    print("\n[2/4] Initializing pipeline...")
    pipeline = BaselinePipeline(
        use_realesrgan=use_realesrgan,
        ocr_engine=MODEL_CONFIG['ocr_engine'],
        use_gpu=MODEL_CONFIG['ocr_use_gpu'],
        verbose=True
    )
    
    if pipeline.ocr is None:
        print("\n✗ ERROR: OCR not available!")
        return None, None
    
    # Run inference
    print("\n[3/4] Running inference...")
    predictions = []
    ground_truths = []
    track_ids = []
    results_list = []
    
    for track_path in tqdm(all_tracks, desc="Processing all tracks"):
        track_data = loader.load_track(track_path)
        
        # Skip if no frames
        if not track_data['lr_frames']:
            continue
        
        # Predict
        pred = pipeline.process_track(track_data['lr_frames'])
        predictions.append(pred)
        
        # Ground truth
        gt = loader.get_ground_truth(track_data)
        ground_truths.append(gt)
        
        # Track ID
        track_id = track_data['track_id']
        track_ids.append(track_id)
        
        # Save result
        results_list.append({
            'track_id': track_id,
            'prediction': pred,
            'ground_truth': gt,
            'correct': pred == gt,
            'edit_distance': None  # Will be calculated later
        })
    
    # Evaluate
    print("\n[4/4] Evaluating results...")
    metrics = calculate_accuracy(predictions, ground_truths)
    
    # Print results
    print_metrics(metrics, "FINAL RESULTS")
    
    # Save results
    if save_results:
        results_df = pd.DataFrame(results_list)
        output_path = EVAL_CONFIG['results_filename']
        results_df.to_csv(output_path, index=False)
        print(f"\n✓ Results saved to {output_path}")
    else:
        results_df = pd.DataFrame(results_list)
    
    # Show sample predictions
    print("\n" + "="*80)
    print("SAMPLE PREDICTIONS (first 20)")
    print("="*80)
    for i in range(min(20, len(results_list))):
        r = results_list[i]
        status = "✓" if r['correct'] else "✗"
        print(f"{status} {r['track_id']}: {r['prediction']:15s} | GT: {r['ground_truth']}")
    
    # Error analysis
    print("\n" + "="*80)
    print("ERROR ANALYSIS")
    print("="*80)
    
    errors = analyze_errors(predictions, ground_truths, track_ids)
    print(f"Total errors: {errors['total_errors']}")
    print(f"  Empty predictions:  {errors['empty_predictions']}")
    print(f"  Wrong length:       {errors['wrong_length']}")
    print(f"  Partial match:      {errors['partial_match']}")
    print(f"  Completely wrong:   {errors['completely_wrong']}")
    
    if errors['error_examples']:
        print("\nFirst 10 error examples:")
        for i, err in enumerate(errors['error_examples'][:10]):
            print(f"  {i+1}. {err['track_id']}: {err['prediction']:15s} → {err['ground_truth']:15s} ({err['category']})")
    
    return results_df, metrics


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train baseline model')
    parser.add_argument('--use_realesrgan', action='store_true',
                       help='Use Real-ESRGAN for SR')
    parser.add_argument('--no_save', action='store_true',
                       help='Do not save results')
    
    args = parser.parse_args()
    
    # Run experiment
    results_df, metrics = run_full_experiment(
        use_realesrgan=args.use_realesrgan,
        save_results=not args.no_save
    )
    
    if metrics is not None:
        print("\n" + "="*80)
        print("✓ EXPERIMENT COMPLETED!")
        print("="*80)
        
        # Summary
        print("\nSummary:")
        print(f"  Exact Match: {metrics['exact_match_accuracy']*100:.2f}%")
        print(f"  Char Acc:    {metrics['character_accuracy']*100:.2f}%")
        
        # Next steps
        print("\nNext steps:")
        print("  1. Analyze error cases in results CSV")
        print("  2. Try Real-ESRGAN: --use_realesrgan")
        print("  3. Adjust preprocessing in config.py")
        print("  4. Implement advanced fusion strategies")
    else:
        print("\n✗ Experiment failed")


if __name__ == "__main__":
    main()