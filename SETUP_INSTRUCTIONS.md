# Setup Instructions for VS Code

## 📁 Project Structure

Create this folder structure in VS Code:

```
icpr26_lpr/
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── config.py                    # Configuration file
├── SETUP_INSTRUCTIONS.md        # This file
│
├── data/
│   ├── __init__.py             # Empty file (makes it a package)
│   └── loader.py               # Data loading utilities
│
├── models/
│   ├── __init__.py             # Empty file
│   └── baseline.py             # Baseline pipeline
│
├── utils/
│   ├── __init__.py             # Empty file
│   ├── preprocessing.py        # Image preprocessing
│   ├── evaluation.py           # Metrics calculation
│   └── visualization.py        # Visualization tools (TODO)
│
├── scripts/
│   ├── quick_test.py           # Quick test on 10 tracks
│   ├── train.py                # Full training script
│   └── download_weights.py     # Download model weights (TODO)
│
├── weights/                     # Model weights directory
│   └── .gitkeep
│
├── results/                     # Results directory
│   └── .gitkeep
│
└── logs/                        # Logs directory
    └── .gitkeep
```

## 🚀 Quick Setup

### Step 1: Create Project Structure

```bash
# Create main directory
mkdir icpr26_lpr
cd icpr26_lpr

# Create subdirectories
mkdir data models utils scripts weights results logs

# Create __init__.py files
touch data/__init__.py models/__init__.py utils/__init__.py

# Create .gitkeep files (to preserve empty directories in git)
touch weights/.gitkeep results/.gitkeep logs/.gitkeep
```

### Step 2: Copy Files

Copy each file content from the artifacts:

1. **Root files:**
   - `README.md` → Copy from artifact "README.md"
   - `requirements.txt` → Copy from artifact "requirements.txt"
   - `config.py` → Copy from artifact "config.py"

2. **data/ folder:**
   - `data/loader.py` → Copy from artifact "data/loader.py"

3. **utils/ folder:**
   - `utils/preprocessing.py` → Copy from artifact "utils/preprocessing.py"
   - `utils/evaluation.py` → Copy from artifact "utils/evaluation.py"

4. **models/ folder:**
   - `models/baseline.py` → Copy from artifact "models/baseline.py"

5. **scripts/ folder:**
   - `scripts/quick_test.py` → Copy from artifact "scripts/quick_test.py"
   - `scripts/train.py` → Copy from artifact "scripts/train.py"

### Step 3: Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 4: Configure Data Path

Edit `config.py`:

```python
# Change this line to your data path
DATA_ROOT = "/path/to/your/ICPR_2026/train/Scenario-B/Brazilian"
```

### Step 5: Verify Installation

```bash
# Test data loader
python -c "from data.loader import ICPR26DataLoader; print('✓ Data loader OK')"

# Test config
python config.py
```

## 🎯 Usage

### Quick Test (10 tracks)

```bash
# Test on 10 tracks
python -m scripts.quick_test

# Test with Real-ESRGAN (if installed)
python -m scripts.quick_test --use_realesrgan

# Test more tracks
python -m scripts.quick_test --n_tracks 50

python -m scripts.quick_test --use_realesrgan --n_tracks 50

# Test ensemble
python -m scripts.test_ensemble 

```
### Full Training

```bash
# Run on all tracks (may take 30-60 minutes)
python scripts/train.py

# With Real-ESRGAN
python scripts/train.py --use_realesrgan

# Without saving results
python scripts/train.py --no_save
```

### Using in Python Code

```python
# Load data
from data.loader import ICPR26DataLoader
loader = ICPR26DataLoader("/path/to/data")
track = loader.load_track(loader.tracks[0])

# Run pipeline
from models.baseline import BaselinePipeline
pipeline = BaselinePipeline()
prediction = pipeline.process_track(track['lr_frames'])

# Evaluate
from utils.evaluation import calculate_accuracy
metrics = calculate_accuracy([prediction], [ground_truth])
```

## 📝 Configuration

### Adjust Model Parameters

Edit `config.py`:

```python
MODEL_CONFIG = {
    'use_realesrgan': False,  # Enable Real-ESRGAN
    'ocr_engine': 'paddleocr',  # or 'easyocr'
    
    # Preprocessing parameters
    'denoise_h': 10,  # Increase for more denoising
    'clahe_clip_limit': 2.0,  # Increase for more contrast
}
```

### Change Fusion Strategy

In `models/baseline.py`, modify `process_track()` method to implement different fusion strategies:
- Highest Confidence (current)
- Character-level Voting
- Weighted Voting

## 🔧 Troubleshooting

### ImportError: No module named 'paddleocr'

```bash
pip install paddleocr paddlepaddle-gpu
```

### OCR Returns Empty Results

1. Check image quality: `python data/loader.py`
2. Adjust preprocessing: Increase `clahe_clip_limit` in config.py
3. Try different OCR engine: Set `ocr_engine='easyocr'` in config.py

### Out of Memory

1. Reduce batch size (not applicable for current implementation)
2. Use CPU instead of GPU: Set `use_gpu=False` in config.py
3. Process fewer tracks at a time

### Real-ESRGAN Not Working

```bash
# Install dependencies
pip install basicsr realesrgan facexlib gfpgan

# Download weights
python scripts/download_weights.py  # TODO: Create this script
```

## 📊 Expected Performance

**Baseline (no Real-ESRGAN):**
- Exact Match: ~30-40%
- Character Accuracy: ~60-70%

**With Improvements:**
- Real-ESRGAN: +5-10%
- Character Voting: +3-5%
- Fine-tuned OCR: +10-15%

## 🚀 Next Steps

1. ✅ Run quick_test to verify setup
2. ✅ Run full training if quick_test shows good results
3. 🔲 Analyze errors in `results/baseline_results.csv`
4. 🔲 Implement character-level voting fusion
5. 🔲 Add Real-ESRGAN support
6. 🔲 Fine-tune OCR on Brazilian plates
7. 🔲 Ensemble multiple models

## 📄 License

MIT License