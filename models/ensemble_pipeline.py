"""
Ensemble pipeline với nhiều preprocessing configs
"""
import cv2
import numpy as np
from typing import List, Tuple
from models.baseline import BaselinePipeline
from utils.preprocessing import preprocess_image
from collections import Counter


class EnsemblePipeline(BaselinePipeline):
    """
    Pipeline chạy nhiều config preprocessing và vote kết quả
    """
    
    def process_track(self, lr_frames: List[np.ndarray]) -> str:
        """
        Process với 3 configs khác nhau
        """
        if not lr_frames:
            return ""
        
        all_predictions = []
        
        # Config 1: Strong denoise + high contrast (baseline)
        pred1 = self._process_with_config(
            lr_frames,
            denoise_h=15,
            clahe_clip=4.0,
            sharpen=1.5
        )
        all_predictions.append(pred1)
        
        # Config 2: Light denoise + extreme contrast
        pred2 = self._process_with_config(
            lr_frames,
            denoise_h=8,
            clahe_clip=6.0,
            sharpen=2.0
        )
        all_predictions.append(pred2)
        
        # Config 3: No denoise + moderate contrast + strong sharpen
        pred3 = self._process_with_config(
            lr_frames,
            denoise_h=0,
            clahe_clip=3.0,
            sharpen=3.0
        )
        all_predictions.append(pred3)
        
        # Character-level voting across all configs
        return self._vote_predictions(all_predictions)
    
    def _process_with_config(self, frames, denoise_h, clahe_clip, sharpen):
        """Process frames với config cụ thể"""
        predictions = []
        confidences = []
        
        for frame in frames:
            if frame is None:
                continue
            
            try:
                # Custom preprocessing
                preprocessed = preprocess_image(
                    frame,
                    apply_denoise=denoise_h > 0,
                    apply_contrast=True,
                    apply_sharpen=True,
                    denoise_params={'h': denoise_h},
                    clahe_params={'clip_limit': clahe_clip},
                    sharpen_params={'amount': sharpen}
                )
                
                # SR + OCR
                sr = self.super_resolve(preprocessed)
                text, conf = self.run_ocr(sr)
                
                if text:
                    predictions.append(text)
                    confidences.append(conf)
                    
            except:
                continue
        
        # Vote trong config này
        if not predictions:
            return ""
        
        max_len = max(len(p) for p in predictions)
        result = []
        
        for pos in range(max_len):
            char_votes = {}
            for pred, conf in zip(predictions, confidences):
                if pos < len(pred):
                    char_votes[pred[pos]] = char_votes.get(pred[pos], 0) + conf
            
            if char_votes:
                result.append(max(char_votes.items(), key=lambda x: x[1])[0])
        
        return ''.join(result)
    
    def _vote_predictions(self, predictions):
        """Vote giữa các configs"""
        predictions = [p for p in predictions if p]  # Remove empty
        
        if not predictions:
            return ""
        
        max_len = max(len(p) for p in predictions)
        result = []
        
        for pos in range(max_len):
            chars = [p[pos] for p in predictions if pos < len(p)]
            if chars:
                # Simple majority vote
                result.append(Counter(chars).most_common(1)[0][0])
        
        return ''.join(result)