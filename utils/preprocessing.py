"""
Image preprocessing utilities
"""
import cv2
import numpy as np
from typing import List, Optional


def denoise_image(img: np.ndarray, 
                  h: int = 10,
                  template_window_size: int = 7,
                  search_window_size: int = 21) -> np.ndarray:
    """
    Apply non-local means denoising
    
    Args:
        img: Input image (BGR)
        h: Filter strength
        template_window_size: Template patch size
        search_window_size: Search area size
        
    Returns:
        Denoised image
    """
    if img is None:
        return None
    
    try:
        denoised = cv2.fastNlMeansDenoisingColored(
            img, None, h, h, 
            template_window_size, 
            search_window_size
        )
        return denoised
    except Exception as e:
        print(f"⚠ Denoising failed: {e}")
        return img


def apply_clahe(img: np.ndarray,
                clip_limit: float = 2.0,
                tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    
    Args:
        img: Input image (BGR)
        clip_limit: Contrast limiting threshold
        tile_grid_size: Size of grid for histogram equalization
        
    Returns:
        Enhanced image
    """
    if img is None:
        return None
    
    try:
        # Convert to LAB color space
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l = clahe.apply(l)
        
        # Merge back
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return enhanced
    except Exception as e:
        print(f"⚠ CLAHE failed: {e}")
        return img


def preprocess_image(img: np.ndarray,
                     apply_denoise: bool = True,
                     apply_contrast: bool = True,
                     apply_sharpen: bool = True,  
                     denoise_params: Optional[dict] = None,
                     clahe_params: Optional[dict] = None,
                     sharpen_params: Optional[dict] = None) -> np.ndarray:
    """
    Complete preprocessing pipeline
    
    Args:
        img: Input image
        apply_denoise: Apply denoising
        apply_contrast: Apply contrast enhancement
        denoise_params: Parameters for denoising
        clahe_params: Parameters for CLAHE
        
    Returns:
        Preprocessed image
    """
    if img is None:
        return None
    
    result = img.copy()
    
    # Denoising
    if apply_denoise:
        params = denoise_params or {}
        result = denoise_image(result, **params)
    
    # Contrast enhancement
    if apply_contrast:
        params = clahe_params or {}
        result = apply_clahe(result, **params)

    # Sharpening
    if apply_sharpen:
        params = sharpen_params or {}
        result = sharpen_image(result, **params)
    
    return result


def align_frames(frames: List[np.ndarray], 
                 reference_idx: Optional[int] = None) -> List[np.ndarray]:
    """
    Align multiple frames using feature matching
    
    Args:
        frames: List of frames to align
        reference_idx: Index of reference frame (default: middle frame)
        
    Returns:
        List of aligned frames
    """
    if len(frames) < 2:
        return frames
    
    # Use middle frame as reference by default
    if reference_idx is None:
        reference_idx = len(frames) // 2
    
    ref_frame = frames[reference_idx]
    aligned_frames = []
    
    # Create ORB detector
    orb = cv2.ORB_create(5000)
    
    for i, frame in enumerate(frames):
        if i == reference_idx:
            aligned_frames.append(frame)
            continue
        
        try:
            # Detect features
            kp1, des1 = orb.detectAndCompute(ref_frame, None)
            kp2, des2 = orb.detectAndCompute(frame, None)
            
            if des1 is None or des2 is None:
                aligned_frames.append(frame)
                continue
            
            # Match features
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda x: x.distance)
            
            # Estimate homography if enough matches
            if len(matches) > 10:
                src_pts = np.float32([kp2[m.trainIdx].pt for m in matches[:50]]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp1[m.queryIdx].pt for m in matches[:50]]).reshape(-1, 1, 2)
                
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                
                if M is not None:
                    h, w = ref_frame.shape[:2]
                    aligned = cv2.warpPerspective(frame, M, (w, h))
                    aligned_frames.append(aligned)
                else:
                    aligned_frames.append(frame)
            else:
                aligned_frames.append(frame)
                
        except Exception as e:
            print(f"⚠ Frame alignment failed: {e}")
            aligned_frames.append(frame)
    
    return aligned_frames


def super_resolve_bicubic(img: np.ndarray, scale: int = 4) -> np.ndarray:
    """
    Simple bicubic upsampling
    
    Args:
        img: Input image
        scale: Upsampling factor
        
    Returns:
        Upsampled image
    """
    if img is None:
        return None
    
    h, w = img.shape[:2]
    return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


def sharpen_image(img: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """
    Sharpen image using unsharp mask
    
    Args:
        img: Input image
        amount: Sharpening amount (0-2)
        
    Returns:
        Sharpened image
    """
    if img is None:
        return None
    
    try:
        # Gaussian blur
        blurred = cv2.GaussianBlur(img, (0, 0), 3)
        
        # Unsharp mask
        sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
        
        return sharpened
    except Exception as e:
        print(f"⚠ Sharpening failed: {e}")
        return img


if __name__ == "__main__":
    # Test preprocessing functions
    import matplotlib.pyplot as plt
    from config import DATA_ROOT
    from data.loader import ICPR26DataLoader
    
    print("Testing preprocessing utilities...")
    
    # Load sample image
    loader = ICPR26DataLoader(DATA_ROOT, verbose=False)
    track = loader.load_track(loader.tracks[0])
    img = track['lr_frames'][0]
    
    # Apply preprocessing
    preprocessed = preprocess_image(img)
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    axes[1].imshow(cv2.cvtColor(preprocessed, cv2.COLOR_BGR2RGB))
    axes[1].set_title('Preprocessed')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('preprocessing_test.png')
    print("✓ Saved preprocessing_test.png")