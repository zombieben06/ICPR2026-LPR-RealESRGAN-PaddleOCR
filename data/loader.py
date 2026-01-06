"""
Data loading utilities for ICPR 2026 LPR dataset
"""
import json
import cv2
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm


class ICPR26DataLoader:
    """
    Data loader for ICPR 2026 Low-Resolution License Plate Recognition dataset
    
    Dataset structure:
        data_root/
        ├── track_10001/
        │   ├── lr-001.jpg
        │   ├── lr-002.jpg
        │   ├── ...
        │   ├── hr-001.jpg (only in training set)
        │   ├── hr-002.jpg
        │   ├── ...
        │   └── annotations.json
        └── track_10002/
            └── ...
    """
    
    def __init__(self, data_root: str, verbose: bool = True):
        """
        Args:
            data_root: Path to dataset root directory
            verbose: Print loading information
        """
        self.data_root = Path(data_root)
        self.verbose = verbose
        
        if not self.data_root.exists():
            raise FileNotFoundError(f"Data root does not exist: {data_root}")
        
        # Get all track directories
        self.tracks = sorted([d for d in self.data_root.iterdir() if d.is_dir()])
        
        if self.verbose:
            print(f"Found {len(self.tracks)} tracks in {data_root}")
    
    def load_track(self, track_path: Path) -> Dict:
        """
        Load single track data
        
        Args:
            track_path: Path to track directory
            
        Returns:
            Dictionary containing:
                - track_id: Track identifier
                - lr_frames: List of 5 low-resolution images
                - hr_frames: List of 5 high-resolution images (if available)
                - annotation: Annotation dictionary (if available)
        """
        track_id = track_path.name
        
        # Load LR frames (always available)
        lr_frames = []
        for i in range(1, 6):
            lr_path = track_path / f"lr-{i:03d}.jpg"
            if lr_path.exists():
                img = cv2.imread(str(lr_path))
                if img is not None:
                    lr_frames.append(img)
                else:
                    if self.verbose:
                        print(f"⚠ Failed to load: {lr_path}")
        
        # Load HR frames (only in training set)
        hr_frames = []
        for i in range(1, 6):
            hr_path = track_path / f"hr-{i:03d}.jpg"
            if hr_path.exists():
                img = cv2.imread(str(hr_path))
                if img is not None:
                    hr_frames.append(img)
        
        # Load annotation (only in training set)
        anno_path = track_path / "annotations.json"
        annotation = None
        if anno_path.exists():
            try:
                with open(anno_path, 'r', encoding='utf-8') as f:
                    annotation = json.load(f)
            except json.JSONDecodeError as e:
                if self.verbose:
                    print(f"⚠ Failed to parse annotation: {anno_path} - {e}")
        
        return {
            'track_id': track_id,
            'lr_frames': lr_frames,
            'hr_frames': hr_frames,
            'annotation': annotation
        }
    
    def get_ground_truth(self, track_data: Dict) -> str:
        """
        Extract ground truth license plate text from annotation
        
        Args:
            track_data: Track data dictionary from load_track()
            
        Returns:
            License plate text (uppercase)
        """
        if track_data['annotation']:
            anno = track_data['annotation']
            
            if isinstance(anno, dict):
                # Try common annotation keys
                for key in ['plate_text', 'license_plate', 'text', 'plate', 'lp', 'gt', 'label']:
                    if key in anno:
                        return str(anno[key]).upper()
                
                # If no known key found, try to extract from any string value
                for value in anno.values():
                    if isinstance(value, str) and len(value) > 0:
                        return str(value).upper()
        
        return ""
    
    def load_all_tracks(self, show_progress: bool = True) -> List[Dict]:
        """
        Load all tracks in the dataset
        
        Args:
            show_progress: Show progress bar
            
        Returns:
            List of track data dictionaries
        """
        all_tracks = []
        
        iterator = tqdm(self.tracks, desc="Loading tracks") if show_progress else self.tracks
        
        for track_path in iterator:
            track_data = self.load_track(track_path)
            all_tracks.append(track_data)
        
        return all_tracks
    
    def get_statistics(self) -> Dict:
        """
        Get dataset statistics
        
        Returns:
            Dictionary with dataset statistics
        """
        stats = {
            'total_tracks': len(self.tracks),
            'has_hr': 0,
            'has_annotation': 0,
            'lr_frame_counts': [],
            'hr_frame_counts': [],
        }
        
        for track_path in self.tracks[:100]:  # Sample first 100
            track_data = self.load_track(track_path)
            
            if track_data['hr_frames']:
                stats['has_hr'] += 1
            
            if track_data['annotation']:
                stats['has_annotation'] += 1
            
            stats['lr_frame_counts'].append(len(track_data['lr_frames']))
            stats['hr_frame_counts'].append(len(track_data['hr_frames']))
        
        return stats
    
    def __len__(self) -> int:
        """Return number of tracks"""
        return len(self.tracks)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get track by index"""
        return self.load_track(self.tracks[idx])


if __name__ == "__main__":
    # Example usage
    from config import DATA_ROOT
    
    print("="*80)
    print("Testing ICPR26DataLoader")
    print("="*80)
    
    # Initialize loader
    loader = ICPR26DataLoader(DATA_ROOT)
    
    # Load first track
    track = loader.load_track(loader.tracks[0])
    print(f"\nSample track: {track['track_id']}")
    print(f"  LR frames: {len(track['lr_frames'])}")
    print(f"  HR frames: {len(track['hr_frames'])}")
    print(f"  Ground truth: {loader.get_ground_truth(track)}")
    
    # Get statistics
    stats = loader.get_statistics()
    print(f"\nDataset statistics (first 100 tracks):")
    print(f"  Total tracks: {stats['total_tracks']}")
    print(f"  With HR images: {stats['has_hr']}/100")
    print(f"  With annotations: {stats['has_annotation']}/100")