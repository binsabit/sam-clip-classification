#!/usr/bin/env python3
"""
CLIP Classifier for Segmented Objects
Loads saved segments and uses CLIP to identify what each object is
"""

import os
import json
import cv2
import torch
from PIL import Image
import numpy as np

# Install: pip install transformers pillow
from transformers import CLIPProcessor, CLIPModel

def load_clip_model():
    """Load CLIP model from HuggingFace"""
    print("Loading CLIP model...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    print("CLIP model loaded!")
    return model, processor

def classify_segments(capture_dir, candidate_labels=None):
    """
    Classify all segments in a capture directory using CLIP

    Args:
        capture_dir: Path to the capture directory (e.g., "capture_1234567890")
        candidate_labels: List of possible object labels to classify
                         If None, uses a default set
    """
    if candidate_labels is None:
        # Default candidate labels - customize this for your use case
        candidate_labels = [
            "a person",
            "a hand",
            "a cup",
            "a bottle",
            "a phone",
            "a book",
            "a laptop",
            "a keyboard",
            "a mouse",
            "a chair",
            "a table",
            "a monitor",
            "a plant",
            "a box",
            "a bag",
            "a pen",
            "a notebook",
            "a glasses",
            "a watch",
            "other object"
        ]

    # Load CLIP model
    model, processor = load_clip_model()

    # Load metadata
    metadata_path = os.path.join(capture_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        print(f"Error: {metadata_path} not found!")
        return

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    print(f"\nClassifying {metadata['num_segments']} segments...")
    print(f"Candidate labels: {candidate_labels}\n")

    results = []

    # Process each segment
    for segment in metadata['segments']:
        seg_id = segment['id']

        # Load the masked segment image
        img_path = os.path.join(capture_dir, segment['masked_image'])
        if not os.path.exists(img_path):
            print(f"Warning: {img_path} not found, skipping...")
            continue

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Prepare inputs for CLIP
        inputs = processor(
            text=candidate_labels,
            images=image,
            return_tensors="pt",
            padding=True
        )

        # Get predictions
        with torch.no_grad():
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)

        # Get top predictions
        top_probs, top_indices = torch.topk(probs[0], k=min(3, len(candidate_labels)))

        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            predictions.append({
                'label': candidate_labels[idx.item()],
                'confidence': prob.item()
            })

        result = {
            'segment_id': seg_id,
            'bbox': segment['bbox'],
            'area': segment['area'],
            'predictions': predictions,
            'best_match': predictions[0]['label'],
            'confidence': predictions[0]['confidence']
        }

        results.append(result)

        # Print result
        print(f"Segment #{seg_id}:")
        print(f"  Bounding Box: ({segment['bbox']['x']}, {segment['bbox']['y']}, "
              f"{segment['bbox']['width']}, {segment['bbox']['height']})")
        print(f"  Area: {segment['area']} pixels")
        print(f"  Top predictions:")
        for i, pred in enumerate(predictions, 1):
            print(f"    {i}. {pred['label']}: {pred['confidence']*100:.1f}%")
        print()

    # Save results
    results_path = os.path.join(capture_dir, "clip_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to: {results_path}")

    # Create annotated image with labels
    create_annotated_image(capture_dir, results)

    return results

def create_annotated_image(capture_dir, results):
    """Create an annotated image with CLIP predictions"""
    # Load the segmented image with boxes
    img_path = os.path.join(capture_dir, "segmented_with_boxes.png")
    if not os.path.exists(img_path):
        print("Warning: segmented_with_boxes.png not found, skipping annotation")
        return

    img = cv2.imread(img_path)

    # Add text labels for each segment
    for result in results:
        bbox = result['bbox']
        x, y = bbox['x'], bbox['y']
        label = result['best_match']
        conf = result['confidence']

        # Create label text
        text = f"{label}: {conf*100:.0f}%"

        # Calculate text position (above the bounding box)
        text_y = max(y - 30, 20)

        # Draw background rectangle for text
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x, text_y - text_h - 5), (x + text_w + 10, text_y + 5),
                     (0, 0, 0), -1)

        # Draw text
        cv2.putText(img, text, (x + 5, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Save annotated image
    output_path = os.path.join(capture_dir, "clip_annotated.png")
    cv2.imwrite(output_path, img)
    print(f"Annotated image saved to: {output_path}")

def main():
    import sys
    import glob

    if len(sys.argv) < 2:
        print("Usage: python clip_classifier.py <capture_directory> [label1] [label2] ...")
        print("\nExample:")
        print("  python clip_classifier.py capture_1234567890")
        print("  python clip_classifier.py capture_1234567890 'a cup' 'a phone' 'a person'")
        print("\nIf no labels provided, uses default object categories.")
        print("\nAvailable captures:")

        # List available capture directories
        capture_dirs = sorted(glob.glob("capture_*"), reverse=True)
        if capture_dirs:
            for cap_dir in capture_dirs[:5]:  # Show last 5
                if os.path.isdir(cap_dir):
                    print(f"  - {cap_dir}")
        else:
            print("  (No captures found. Run sam.py and save a capture first!)")
        sys.exit(1)

    capture_dir = sys.argv[1]

    # Handle if user provided the PNG file instead of directory
    if capture_dir.endswith('.png'):
        # Extract timestamp from filename like "capture_view_1767978350.png"
        if 'capture_view_' in capture_dir:
            timestamp = capture_dir.split('capture_view_')[1].replace('.png', '')
            capture_dir = f"capture_{timestamp}"
            print(f"Note: You provided a PNG file. Using directory: {capture_dir}")
        else:
            print(f"Error: '{capture_dir}' appears to be a PNG file.")
            print("Please provide the capture directory instead (e.g., capture_1234567890)")
            sys.exit(1)

    # Check if directory exists
    if not os.path.exists(capture_dir):
        print(f"Error: Directory '{capture_dir}' not found!")
        print("\nAvailable captures:")
        capture_dirs = sorted(glob.glob("capture_*"), reverse=True)
        if capture_dirs:
            for cap_dir in capture_dirs[:5]:
                if os.path.isdir(cap_dir):
                    print(f"  - {cap_dir}")
        else:
            print("  (No captures found)")
        sys.exit(1)

    if not os.path.isdir(capture_dir):
        print(f"Error: '{capture_dir}' is not a directory!")
        sys.exit(1)

    # Get custom labels if provided
    custom_labels = None
    if len(sys.argv) > 2:
        custom_labels = sys.argv[2:]
        print(f"Using custom labels: {custom_labels}")

    # Classify segments
    classify_segments(capture_dir, custom_labels)

if __name__ == "__main__":
    main()
