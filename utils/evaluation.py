"""
Evaluation metrics for license plate recognition
"""
from typing import List, Dict, Tuple
import numpy as np
from collections import Counter


def calculate_exact_match(predictions: List[str], ground_truths: List[str]) -> float:
    """
    Calculate exact match accuracy
    
    Args:
        predictions: List of predicted texts
        ground_truths: List of ground truth texts
        
    Returns:
        Exact match accuracy (0-1)
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("Predictions and ground truths must have same length")
    
    n_samples = len(predictions)
    if n_samples == 0:
        return 0.0
    
    exact_matches = sum(1 for pred, gt in zip(predictions, ground_truths) if pred == gt)
    return exact_matches / n_samples


def calculate_character_accuracy(predictions: List[str], ground_truths: List[str]) -> float:
    """
    Calculate character-level accuracy
    
    Args:
        predictions: List of predicted texts
        ground_truths: List of ground truth texts
        
    Returns:
        Character accuracy (0-1)
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("Predictions and ground truths must have same length")
    
    total_chars = 0
    correct_chars = 0
    
    for pred, gt in zip(predictions, ground_truths):
        max_len = max(len(pred), len(gt))
        total_chars += max_len
        
        for i in range(max_len):
            if i < len(pred) and i < len(gt) and pred[i] == gt[i]:
                correct_chars += 1
    
    if total_chars == 0:
        return 0.0
    
    return correct_chars / total_chars


def calculate_edit_distance(s1: str, s2: str) -> int:
    """
    Calculate Levenshtein edit distance
    
    Args:
        s1: First string
        s2: Second string
        
    Returns:
        Edit distance
    """
    if len(s1) < len(s2):
        return calculate_edit_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            # Cost of insertions, deletions, substitutions
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


def calculate_average_edit_distance(predictions: List[str], ground_truths: List[str]) -> float:
    """
    Calculate average edit distance
    
    Args:
        predictions: List of predicted texts
        ground_truths: List of ground truth texts
        
    Returns:
        Average edit distance
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("Predictions and ground truths must have same length")
    
    if len(predictions) == 0:
        return 0.0
    
    total_distance = sum(calculate_edit_distance(pred, gt) 
                        for pred, gt in zip(predictions, ground_truths))
    
    return total_distance / len(predictions)


def calculate_accuracy(predictions: List[str], ground_truths: List[str]) -> Dict:
    """
    Calculate all accuracy metrics
    
    Args:
        predictions: List of predicted texts
        ground_truths: List of ground truth texts
        
    Returns:
        Dictionary with all metrics
    """
    n_samples = len(predictions)
    exact_matches = sum(1 for p, g in zip(predictions, ground_truths) if p == g)
    empty_predictions = predictions.count('')
    
    metrics = {
        'n_samples': n_samples,
        'exact_matches': exact_matches,
        'exact_match_accuracy': calculate_exact_match(predictions, ground_truths),
        'character_accuracy': calculate_character_accuracy(predictions, ground_truths),
        'average_edit_distance': calculate_average_edit_distance(predictions, ground_truths),
        'empty_predictions': empty_predictions,
        'empty_prediction_rate': empty_predictions / n_samples if n_samples > 0 else 0,
    }
    
    return metrics


def analyze_errors(predictions: List[str], 
                   ground_truths: List[str],
                   track_ids: List[str] = None) -> Dict:
    """
    Analyze prediction errors
    
    Args:
        predictions: List of predicted texts
        ground_truths: List of ground truth texts
        track_ids: Optional list of track IDs
        
    Returns:
        Dictionary with error analysis
    """
    errors = {
        'total_errors': 0,
        'empty_predictions': 0,
        'wrong_length': 0,
        'partial_match': 0,
        'completely_wrong': 0,
        'error_examples': [],
    }
    
    for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        if pred != gt:
            errors['total_errors'] += 1
            
            # Categorize error
            if pred == '':
                errors['empty_predictions'] += 1
                category = 'empty'
            elif len(pred) != len(gt):
                errors['wrong_length'] += 1
                category = 'length_mismatch'
            elif any(p == g for p, g in zip(pred, gt)):
                errors['partial_match'] += 1
                category = 'partial'
            else:
                errors['completely_wrong'] += 1
                category = 'completely_wrong'
            
            # Save example
            track_id = track_ids[i] if track_ids else f"track_{i}"
            errors['error_examples'].append({
                'track_id': track_id,
                'prediction': pred,
                'ground_truth': gt,
                'category': category,
                'edit_distance': calculate_edit_distance(pred, gt),
            })
    
    return errors


def print_metrics(metrics: Dict, title: str = "Evaluation Metrics"):
    """
    Print metrics in formatted way
    
    Args:
        metrics: Metrics dictionary
        title: Title for the output
    """
    print("\n" + "="*80)
    print(title)
    print("="*80)
    print(f"Total Samples:        {metrics['n_samples']}")
    print(f"Exact Matches:        {metrics['exact_matches']}/{metrics['n_samples']}")
    print(f"Exact Match Accuracy: {metrics['exact_match_accuracy']*100:.2f}%")
    print(f"Character Accuracy:   {metrics['character_accuracy']*100:.2f}%")
    print(f"Avg Edit Distance:    {metrics['average_edit_distance']:.2f}")
    print(f"Empty Predictions:    {metrics['empty_predictions']}/{metrics['n_samples']} ({metrics['empty_prediction_rate']*100:.1f}%)")
    print("="*80)


if __name__ == "__main__":
    # Test evaluation functions
    print("Testing evaluation utilities...")
    
    # Sample data
    predictions = ['ABC1234', 'DEF5678', '', 'GHI9012', 'ABC1235']
    ground_truths = ['ABC1234', 'DEF5679', 'JKL3456', 'GHI9012', 'ABC1234']
    track_ids = ['track_1', 'track_2', 'track_3', 'track_4', 'track_5']
    
    # Calculate metrics
    metrics = calculate_accuracy(predictions, ground_truths)
    print_metrics(metrics, "Test Metrics")
    
    # Analyze errors
    errors = analyze_errors(predictions, ground_truths, track_ids)
    print(f"\nError Analysis:")
    print(f"  Total errors: {errors['total_errors']}")
    print(f"  Empty predictions: {errors['empty_predictions']}")
    print(f"  Wrong length: {errors['wrong_length']}")
    print(f"  Partial match: {errors['partial_match']}")
    print(f"  Completely wrong: {errors['completely_wrong']}")
    
    print("\n✓ Evaluation utilities test completed")