from models.ensemble_pipeline import EnsemblePipeline
from data.loader import ICPR26DataLoader
from utils.evaluation import calculate_accuracy, print_metrics
from tqdm import tqdm

loader = ICPR26DataLoader("dataset/train/Scenario-B/Brazilian")
pipeline = EnsemblePipeline(verbose=False)

predictions = []
ground_truths = []

for track_path in tqdm(loader.tracks[:10]):
    track = loader.load_track(track_path)
    pred = pipeline.process_track(track['lr_frames'])
    gt = loader.get_ground_truth(track)
    
    predictions.append(pred)
    ground_truths.append(gt)
    print(f"{'✓' if pred==gt else '✗'} {track['track_id']}: {pred:15s} | GT: {gt}")

metrics = calculate_accuracy(predictions, ground_truths)
print_metrics(metrics, "ENSEMBLE RESULTS")