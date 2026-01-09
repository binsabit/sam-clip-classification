# RealSense Camera + SAM Segmentation + CLIP Classification

Real-time camera feed with SAM segmentation and CLIP object classification pipeline.

## Features

- **Real-time camera feed** from Intel RealSense camera
- **On-demand segmentation** - Capture and segment frames with a button click
- **GUI controls** - Easy-to-use buttons for capture, save, and quit
- **Bounding box extraction** - Automatically creates bounding boxes around segments
- **Individual segment crops** - Saves each segment as a separate image
- **CLIP integration** - Classify segmented objects using OpenAI's CLIP model

## Installation

```bash
# Install RealSense SDK
pip install pyrealsense2

# Install computer vision and deep learning libraries
pip install opencv-python numpy torch torchvision

# Install SAM (Segment Anything Model)
pip install git+https://github.com/facebookresearch/segment-anything.git

# Install CLIP dependencies
pip install transformers pillow

# Download SAM checkpoint
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

## Usage

### 1. Run the Segmentation Interface

```bash
python sam.py
```

**Controls:**
- **CAPTURE button** - Capture current frame and segment it
- **SAVE button** - Save current view with bounding boxes and individual segments
- **QUIT button** - Exit the application
- **Keyboard shortcuts**: `c` to capture, `s` to save, `q` to quit

### 2. What Gets Saved

When you click SAVE after capturing a frame, the system creates:

```
capture_<timestamp>/
├── original.png                    # Original captured frame
├── segmented_with_boxes.png        # Segmentation with bounding boxes and labels
├── segment_1_original.png          # Individual segment crops (original)
├── segment_1_masked.png            # Individual segment crops (masked)
├── segment_2_original.png
├── segment_2_masked.png
├── ...
└── metadata.json                   # Bounding box coordinates and metadata
```

**metadata.json example:**
```json
{
  "timestamp": 1234567890,
  "num_segments": 3,
  "segments": [
    {
      "id": 1,
      "bbox": {"x": 120, "y": 80, "width": 150, "height": 200},
      "area": 25000,
      "masked_image": "segment_1_masked.png",
      "original_image": "segment_1_original.png"
    },
    ...
  ]
}
```

### 3. Classify Segments with CLIP

After saving segments, use CLIP to identify what each object is:

```bash
# Use default object categories
python clip_classifier.py capture_1234567890

# Use custom categories
python clip_classifier.py capture_1234567890 "a cup" "a phone" "a laptop" "a person"
```

**Output:**
```
Segment #1:
  Bounding Box: (120, 80, 150, 200)
  Area: 25000 pixels
  Top predictions:
    1. a cup: 92.3%
    2. a bottle: 5.1%
    3. a glass: 2.6%

Segment #2:
  ...
```

Creates:
- `clip_results.json` - Classification results with confidence scores
- `clip_annotated.png` - Image with CLIP labels overlaid on segments

## Customization

### Change SAM Model

Edit `sam.py`:
```python
# Use larger model for better accuracy (slower)
mask_generator = setup_sam(model_type="vit_h",
                          checkpoint_path="sam_vit_h_4b8939.pth")

# Use smaller model for faster processing
mask_generator = setup_sam(model_type="vit_b",
                          checkpoint_path="sam_vit_b_01ec64.pth")
```

### Customize CLIP Categories

Edit `clip_classifier.py` or pass categories as arguments:
```python
candidate_labels = [
    "a person",
    "a hand",
    "a cup",
    "a phone",
    # Add your custom categories here
]
```

Or via command line:
```bash
python clip_classifier.py capture_1234567890 "category1" "category2" "category3"
```

## Troubleshooting

### Camera not found
- Ensure RealSense camera is connected
- Check camera permissions
- Test with `realsense-viewer` utility

### SAM model not loading
- Download the correct checkpoint file
- Verify checkpoint path in `setup_sam()` function

### Segmentation is slow
- Use smaller SAM model (vit_b instead of vit_h)
- Reduce `points_per_side` parameter in `setup_sam()`

### CLIP classification errors
- Ensure transformers library is installed: `pip install transformers`
- Check internet connection (first run downloads model)

## Pipeline Workflow

1. **Capture**: Click CAPTURE button to freeze and segment current frame
2. **Review**: View segmentation results in real-time
3. **Save**: Click SAVE to export segments with bounding boxes
4. **Classify**: Run CLIP classifier to identify objects
5. **Analyze**: Use saved crops and metadata for further processing

## File Structure

```
clip-sam/
├── sam.py                  # Main segmentation application
├── clip_classifier.py      # CLIP classification script
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── sam_vit_b_01ec64.pth   # SAM model checkpoint
└── capture_*/             # Saved captures with segments
```

## Notes

- Segments are sorted by area (largest first)
- Each segment gets a unique ID starting from 1
- Masked images have transparent/black backgrounds where the segment isn't
- Original crops maintain the full rectangular bounding box
- CLIP works best with clear, unoccluded objects
- Use masked images for CLIP to focus on the actual object
