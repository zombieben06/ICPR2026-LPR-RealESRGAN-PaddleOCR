"""
Baseline pipeline for license plate recognition
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
from utils.preprocessing import preprocess_image, super_resolve_bicubic


class BaselinePipeline:
    """
    Baseline Pipeline: Preprocessing + SR + OCR + Fusion
    
    Pipeline:
        1. Preprocessing (denoise + CLAHE)
        2. Super-resolution (bicubic or Real-ESRGAN)
        3. OCR (PaddleOCR)
        4. Fusion (highest confidence)
    """
    
    def __init__(self, 
                 use_realesrgan: bool = False,
                 ocr_engine: str = 'paddleocr',
                 use_gpu: bool = True,
                 verbose: bool = True):
        """
        Args:
            use_realesrgan: Use Real-ESRGAN for SR (requires installation)
            ocr_engine: OCR engine ('paddleocr' or 'easyocr')
            use_gpu: Use GPU for OCR
            verbose: Print initialization messages
        """
        self.use_realesrgan = use_realesrgan
        self.ocr_engine_name = ocr_engine
        self.use_gpu = use_gpu
        self.verbose = verbose
        
        # Initialize models
        self.sr_model = None
        self.ocr = None
        
        self._load_sr_model()
        self._load_ocr()
    
    def _load_sr_model(self):
        """Load super-resolution model"""
        if not self.use_realesrgan:
            if self.verbose:
                print("✓ Using bicubic SR (no Real-ESRGAN)")
            return
        
        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            from config import MODEL_CONFIG
            
            model = RRDBNet(
                num_in_ch=3, num_out_ch=3, num_feat=64,
                num_block=23, num_grow_ch=32, scale=4
            )
            
            model_path = MODEL_CONFIG['sr_model_path']
            if not model_path.exists():
                if self.verbose:
                    print(f"⚠ Real-ESRGAN weights not found: {model_path}")
                    print("  Falling back to bicubic SR")
                self.use_realesrgan = False
                return
            
            self.sr_model = RealESRGANer(
                scale=4,
                model_path=str(model_path),
                model=model,
                half=False
            )
            
            if self.verbose:
                print("✓ Real-ESRGAN loaded")
                
        except ImportError as e:
            if self.verbose:
                print(f"⚠ Real-ESRGAN not available: {e}")
                print("  Install: pip install basicsr realesrgan")
                print("  Falling back to bicubic SR")
            self.use_realesrgan = False
        except Exception as e:
            if self.verbose:
                print(f"✗ Real-ESRGAN load failed: {e}")
            self.use_realesrgan = False
    
    def _load_ocr(self):
        """Load OCR engine"""
        if self.verbose:
            print(f"Loading OCR engine: {self.ocr_engine_name}...")
        
        if self.ocr_engine_name == 'paddleocr':
            self._load_paddleocr()
        elif self.ocr_engine_name == 'easyocr':
            self._load_easyocr()
        else:
            raise ValueError(f"Unknown OCR engine: {self.ocr_engine_name}")
    
    def _load_paddleocr(self):
        """Load PaddleOCR"""
        try:
            from paddleocr import PaddleOCR
            
            # Try GPU first
            if self.use_gpu:
                try:
                    self.ocr = PaddleOCR(
                        use_angle_cls=True,
                        lang='en',
                        show_log=False,
                        use_gpu=True
                    )
                    if self.verbose:
                        print("✓ PaddleOCR loaded (GPU)")
                    return
                except Exception as e:
                    if self.verbose:
                        print(f"⚠ PaddleOCR GPU failed: {e}")
            
            # Fallback to CPU
            self.ocr = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                show_log=False,
                use_gpu=False
            )
            if self.verbose:
                print("✓ PaddleOCR loaded (CPU)")
                
        except Exception as e:
            if self.verbose:
                print(f"✗ PaddleOCR failed: {e}")
                print("  Install: pip install paddleocr paddlepaddle-gpu")
            self.ocr = None
    
    def _load_easyocr(self):
        """Load EasyOCR"""
        try:
            import easyocr
            self.ocr = easyocr.Reader(['en'], gpu=self.use_gpu)
            if self.verbose:
                print("✓ EasyOCR loaded")
        except Exception as e:
            if self.verbose:
                print(f"✗ EasyOCR failed: {e}")
                print("  Install: pip install easyocr")
            self.ocr = None
    
    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """Preprocess image"""
        from config import MODEL_CONFIG
        
        return preprocess_image(
            img,
            apply_denoise=True,
            apply_contrast=True,
            apply_sharpen=MODEL_CONFIG.get('use_sharpening', True),
            denoise_params={
                'h': MODEL_CONFIG['denoise_h'],
                'template_window_size': MODEL_CONFIG['denoise_template_window_size'],
                'search_window_size': MODEL_CONFIG['denoise_search_window_size'],
            },
            sharpen_params={
                'amount': MODEL_CONFIG.get('sharpen_amount', 1.5)
            },
            clahe_params={
                'clip_limit': MODEL_CONFIG['clahe_clip_limit'],
                'tile_grid_size': MODEL_CONFIG['clahe_tile_grid_size'],
            }
        )
    
    def crop_plate_roi(self, img: np.ndarray) -> np.ndarray:
        """
        Crop license plate ROI (Brazilian plates: center-lower region)
        """
        if img is None:
            return None

        h, w = img.shape[:2]

        roi = img[
            int(0.45 * h): int(0.75 * h),
            int(0.2 * w):  int(0.8 * w)
        ]
        return roi
    
    def preprocess_for_ocr(self, img: np.ndarray) -> np.ndarray:
        """
        Strong preprocessing for OCR
        """
        if img is None:
            return None

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Otsu threshold
        _, th = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return th

    def normalize_brazil_plate(self, text: str) -> str:
        import re
        if not text:
            return ""

        text = text.upper()
        text = re.sub(r'[^A-Z0-9]', '', text)

        # Common OCR confusions
        text = (
            text.replace('O', '0')
                .replace('I', '1')
                .replace('Z', '2')
                .replace('S', '5')
                .replace('B', '8')
        )

        return text
    
    def vote_characters(self, texts: List[str]) -> str:
        from collections import Counter
        if not texts:
            return ""

        max_len = max(len(t) for t in texts)
        final = ""

        for i in range(max_len):
            chars = [t[i] for t in texts if len(t) > i]
            if chars:
                final += Counter(chars).most_common(1)[0][0]

        return final
    
    def super_resolve(self, img: np.ndarray) -> np.ndarray:
        """Apply super-resolution"""
        if img is None:
            return None
        
        try:
            if self.use_realesrgan and self.sr_model:
                output, _ = self.sr_model.enhance(img, outscale=4)
                return output
            else:
                return super_resolve_bicubic(img, scale=4)
        except Exception as e:
            if self.verbose:
                print(f"⚠ SR failed: {e}")
            return super_resolve_bicubic(img, scale=4)
    
    def run_ocr(self, img: np.ndarray) -> Tuple[str, float]:
        """
        Run OCR on image
        
        Returns:
            (text, confidence)
        """
        if self.ocr is None or img is None:
            return "", 0.0
        
        try:
            if self.ocr_engine_name == 'paddleocr':
                return self._run_paddleocr(img)
            elif self.ocr_engine_name == 'easyocr':
                return self._run_easyocr(img)
        except Exception as e:
            if self.verbose:
                print(f"⚠ OCR error: {e}")
        
        return "", 0.0
    
    def _run_paddleocr(self, img: np.ndarray) -> Tuple[str, float]:
        """Run PaddleOCR"""
        result = self.ocr.ocr(img, cls=True)
        
        if result and result[0]:
            best_text = ""
            best_conf = 0.0
            
            for line in result[0]:
                text, conf = line[1]
                if conf > best_conf:
                    best_text = text
                    best_conf = conf
            
            # Clean text: keep only alphanumeric, convert to uppercase
            clean_text = ''.join(c for c in best_text if c.isalnum()).upper()
            return clean_text, best_conf
        
        return "", 0.0
    
    def _run_easyocr(self, img: np.ndarray) -> Tuple[str, float]:
        """Run EasyOCR"""
        result = self.ocr.readtext(img)
        
        if result:
            best_text = ""
            best_conf = 0.0
            
            for (bbox, text, conf) in result:
                if conf > best_conf:
                    best_text = text
                    best_conf = conf
            
            clean_text = ''.join(c for c in best_text if c.isalnum()).upper()
            return clean_text, best_conf
        
        return "", 0.0
    
    # def process_track(self, lr_frames: List[np.ndarray]) -> str:
    #     """
    #     Process track (5 LR frames) and return prediction
        
    #     Strategy: Highest Confidence
        
    #     Args:
    #         lr_frames: List of 5 low-resolution frames
            
    #     Returns:
    #         Predicted license plate text
    #     """
    #     if not lr_frames:
    #         return ""

    #     texts = []

    #     for frame in lr_frames:
    #         if frame is None:
    #             continue

    #         try:
    #             # Preprocess (global)
    #             pre = self.preprocess(frame)
    #             if pre is None:
    #                 continue

    #             # Super-resolution
    #             sr = self.super_resolve(pre)
    #             if sr is None:
    #                 continue

    #             # Crop ROI
    #             roi = self.crop_plate_roi(sr)
    #             if roi is None:
    #                 continue

    #             # OCR-specific preprocess
    #             ocr_img = self.preprocess_for_ocr(roi)

    #             # OCR
    #             text, conf = self.run_ocr(ocr_img)

    #             # Normalize
    #             text = self.normalize_brazil_plate(text)

    #             if text:
    #                 texts.append(text)

    #         except Exception as e:
    #             if self.verbose:
    #                 print(f"⚠ Frame processing error: {e}")
    #             continue

    #     # Voting across frames
    #     return self.vote_characters(texts)

    # def process_track(self, lr_frames: List[np.ndarray]) -> str:
    #     if not lr_frames: return ""
        
    #     all_frame_texts = []
        
    #     for frame in lr_frames:
    #         if frame is None: continue

    #         # 2. Tiền xử lý nhẹ trên vùng nhỏ
    #         pre = self.preprocess(frame)

    #         # 3. Super Resolution trên vùng nhỏ (NHANH HƠN NHIỀU)
    #         sr_roi = self.super_resolve(pre)
            
    #         # 1. Crop vùng nghi ngờ trước để tiết kiệm CPU
    #         roi_lr = self.crop_plate_roi(sr_roi) 
            
    #         # 4. OCR trên vùng đã làm nét
    #         ocr_img = self.preprocess_for_ocr(roi_lr)
    #         text, conf = self.run_ocr(ocr_img)
            
    #         # 5. Chuẩn hóa
    #         text = self.normalize_brazil_plate(text)
    #         if text:
    #             all_frame_texts.append(text)
        
    #     # 6. Thay vì lấy Best Conf, hãy dùng Voting để ổn định kết quả
    #     return self.vote_characters(all_frame_texts)

    def process_track(self, lr_frames: List[np.ndarray]) -> str:
        """
        Process track (5 LR frames) and return prediction
        
        Strategy: Character-level Voting
        
        Args:
            lr_frames: List of 5 low-resolution frames
            
        Returns:
            Predicted license plate text
        """
        if not lr_frames:
            return ""
        
        all_predictions = []
        all_confidences = []
        
        # Step 1-3: Process all frames
        for frame in lr_frames:
            if frame is None:
                continue
            
            try:
                # Preprocess
                preprocessed = self.preprocess(frame)
                if preprocessed is None:
                    continue
                
                # Super-resolve
                sr_frame = self.super_resolve(preprocessed)
                if sr_frame is None:
                    continue
                
                # OCR
                text, conf = self.run_ocr(sr_frame)
                
                # Collect results
                if text:  # Chỉ lưu khi có text
                    all_predictions.append(text)
                    all_confidences.append(conf)
                    
            except Exception as e:
                if self.verbose:
                    print(f"⚠ Frame processing error: {e}")
                continue
        
        # Step 4: Character-level voting (NEW!)
        if not all_predictions:
            return ""
        
        # Find max length
        max_len = max(len(pred) for pred in all_predictions)
        
        # Vote for each character position
        result = []
        for pos in range(max_len):
            char_votes = {}
            
            for pred, conf in zip(all_predictions, all_confidences):
                if pos < len(pred):
                    char = pred[pos]
                    # Accumulate weighted votes
                    char_votes[char] = char_votes.get(char, 0) + conf
            
            # Choose character with highest vote
            if char_votes:
                best_char = max(char_votes.items(), key=lambda x: x[1])[0]
                result.append(best_char)
        
        return ''.join(result)


if __name__ == "__main__":
    # Test baseline pipeline
    from config import DATA_ROOT
    from data.loader import ICPR26DataLoader
    
    print("="*80)
    print("Testing Baseline Pipeline")
    print("="*80)
    
    # Load data
    loader = ICPR26DataLoader(DATA_ROOT, verbose=False)
    track = loader.load_track(loader.tracks[0])
    
    # Initialize pipeline
    pipeline = BaselinePipeline(ocr_engine='paddleocr', use_realesrgan=False, verbose=True)
    
    if pipeline.ocr is None:
        print("\n✗ OCR not available, cannot test")
    else:
        # Process track
        print(f"\nProcessing track: {track['track_id']}")
        prediction = pipeline.process_track(track['lr_frames'])
        ground_truth = loader.get_ground_truth(track)
        
        print(f"\nResult:")
        print(f"  Prediction:   {prediction}")
        print(f"  Ground Truth: {ground_truth}")
        print(f"  Match: {'✓' if prediction == ground_truth else '✗'}")