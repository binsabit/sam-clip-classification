#!/usr/bin/env python3
"""
RealSense Camera + SAM Segmentation
Real-time continuous segmentation with side-by-side view
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import time
import threading
from queue import Queue
import json
import os

def setup_sam(model_type="vit_b", checkpoint_path="sam_vit_b_01ec64.pth"):
    """
    Initialize SAM model
    model_type options: "vit_h", "vit_l", "vit_b"
    """
    print(f"Loading SAM model ({model_type})...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    sam.to(device=device)
    
    # Create automatic mask generator with optimized settings for real-time
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=24,  # Reduced for faster processing
        pred_iou_thresh=0.88,
        stability_score_thresh=0.92,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=100,  # Minimum area to filter small segments
    )
    
    print("SAM model loaded successfully!")
    return mask_generator

def apply_masks_to_image(image, masks, alpha=0.5, draw_boxes=False):
    """
    Apply colored masks to the image with transparency
    Optionally draw bounding boxes around each segment
    """
    if len(masks) == 0:
        return image

    # Sort masks by area (largest first)
    sorted_masks = sorted(masks, key=lambda x: x['area'], reverse=True)

    # Create overlay
    overlay = image.copy()

    # Generate random colors for each mask
    np.random.seed(42)  # For consistent colors
    colors = np.random.randint(0, 255, size=(len(sorted_masks), 3), dtype=np.uint8)

    for idx, mask_data in enumerate(sorted_masks):
        mask = mask_data['segmentation']
        color = colors[idx]

        # Apply color to mask region
        overlay[mask] = overlay[mask] * 0.5 + color * 0.5

        # Draw contours
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, color.tolist(), 2)

        # Draw bounding box if requested
        if draw_boxes and 'bbox' in mask_data:
            x, y, w, h = mask_data['bbox']
            cv2.rectangle(overlay, (int(x), int(y)), (int(x + w), int(y + h)),
                         color.tolist(), 3)
            # Add segment number label
            cv2.putText(overlay, f"#{idx+1}", (int(x), int(y)-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color.tolist(), 2)

    # Blend with original image
    result = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
    return result

def extract_segment_crops(image, masks):
    """
    Extract individual cropped images for each segmented region
    Returns list of (crop_image, bbox, mask) tuples
    """
    crops = []

    # Sort masks by area (largest first)
    sorted_masks = sorted(masks, key=lambda x: x['area'], reverse=True)

    for idx, mask_data in enumerate(sorted_masks):
        if 'bbox' not in mask_data:
            continue

        x, y, w, h = mask_data['bbox']
        x, y, w, h = int(x), int(y), int(w), int(h)

        # Crop the image
        crop = image[y:y+h, x:x+w].copy()

        # Crop the mask
        mask_crop = mask_data['segmentation'][y:y+h, x:x+w]

        # Apply mask to crop (make background transparent/black)
        crop_masked = crop.copy()
        crop_masked[~mask_crop] = 0

        crops.append({
            'image': crop,
            'masked_image': crop_masked,
            'bbox': (x, y, w, h),
            'mask': mask_crop,
            'area': mask_data['area'],
            'segment_id': idx + 1
        })

    return crops

class Button:
    """Simple button class for OpenCV GUI"""
    def __init__(self, x, y, width, height, text, color=(0, 120, 255)):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.text = text
        self.color = color
        self.hover_color = (0, 180, 255)
        self.is_hovered = False

    def draw(self, img):
        """Draw button on image"""
        color = self.hover_color if self.is_hovered else self.color
        # Draw filled rectangle
        cv2.rectangle(img, (self.x, self.y),
                     (self.x + self.width, self.y + self.height),
                     color, -1)
        # Draw border
        cv2.rectangle(img, (self.x, self.y),
                     (self.x + self.width, self.y + self.height),
                     (255, 255, 255), 2)
        # Draw text
        text_size = cv2.getTextSize(self.text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x = self.x + (self.width - text_size[0]) // 2
        text_y = self.y + (self.height + text_size[1]) // 2
        cv2.putText(img, self.text, (text_x, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def is_clicked(self, x, y):
        """Check if coordinates are inside button"""
        return (self.x <= x <= self.x + self.width and
                self.y <= y <= self.y + self.height)

    def update_hover(self, x, y):
        """Update hover state"""
        self.is_hovered = self.is_clicked(x, y)

def segmentation_thread(mask_generator, input_queue, output_queue, capture_queue, capture_result_queue):
    """
    Background thread for segmentation
    Handles both continuous and capture segmentation
    """
    import time
    while True:
        # Check for capture requests first (higher priority)
        if not capture_queue.empty():
            rgb_image, timestamp = capture_queue.get()

            # Clear any other pending captures to avoid backlog
            while not capture_queue.empty():
                try:
                    capture_queue.get_nowait()
                except:
                    break

            # Run segmentation for captured frame
            try:
                print("Segmentation thread: Processing capture...")
                masks = mask_generator.generate(rgb_image)
                capture_result_queue.put((masks, timestamp))
                print(f"Segmentation thread: Done! Found {len(masks)} segments")
            except Exception as e:
                print(f"Capture segmentation error: {e}")
                capture_result_queue.put(([], timestamp))

        # Small sleep to prevent busy-waiting
        time.sleep(0.01)

def main():
    # Setup RealSense camera
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Get device info
    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()
    
    print("=" * 70)
    print("RealSense Camera + SAM Real-Time Segmentation")
    print("=" * 70)
    print("\nCamera device found:")
    print(f"  Name: {device.get_info(rs.camera_info.name)}")
    print(f"  Serial Number: {device.get_info(rs.camera_info.serial_number)}")
    
    # Enable streams
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    # Start streaming
    print("\nStarting camera streams...")
    pipeline.start(config)
    
    # Setup SAM
    try:
        mask_generator = setup_sam()
    except Exception as e:
        print(f"\nError loading SAM model: {e}")
        print("\nPlease download the SAM checkpoint:")
        print("  wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth")
        print("Or use a smaller model (vit_l or vit_b)")
        pipeline.stop()
        return
    
    print("\n" + "=" * 70)
    print("Starting continuous segmentation...")
    print("Three-panel view: Live Feed | Captured Frame | Segmentation")
    print("\nGUI Controls:")
    print("  Click 'CAPTURE' button to capture and segment current frame")
    print("  Click 'SAVE' button to save current view")
    print("  Click 'QUIT' button or press 'q' to exit")
    print("=" * 70)
    print()

    # Create queues for thread communication
    input_queue = Queue(maxsize=2)
    output_queue = Queue(maxsize=2)
    capture_queue = Queue(maxsize=2)
    capture_result_queue = Queue(maxsize=2)

    # Start segmentation thread
    seg_thread = threading.Thread(
        target=segmentation_thread,
        args=(mask_generator, input_queue, output_queue, capture_queue, capture_result_queue),
        daemon=True
    )
    seg_thread.start()

    # FPS tracking
    fps_time = time.time()
    fps_counter = 0
    current_fps = 0

    # Capture state
    captured_frame = None
    captured_masks = None
    captured_segmented = None
    is_processing_capture = False

    # Mouse state
    mouse_x = 0
    mouse_y = 0

    # Mouse callback function
    def mouse_callback(event, x, y, _flags, param):
        nonlocal mouse_x, mouse_y, captured_frame, captured_segmented, rgb_image, color_image, is_processing_capture, captured_masks
        mouse_x, mouse_y = x, y

        if event == cv2.EVENT_LBUTTONDOWN:
            buttons = param
            if buttons['capture'].is_clicked(x, y):
                if not is_processing_capture:
                    print("Capturing frame...")
                    captured_frame = color_image.copy()
                    captured_segmented = None
                    is_processing_capture = True
                    capture_queue.put((rgb_image.copy(), time.time()))
                else:
                    print("Already processing a capture, please wait...")
            elif buttons['save'].is_clicked(x, y):
                timestamp = int(time.time())

                # Save the main view
                main_filename = f"capture_view_{timestamp}.png"
                cv2.imwrite(main_filename, param['last_frame'])
                print(f"\nSaved main view to: {main_filename}")

                # If we have captured frame and masks, save with bounding boxes and crops
                if captured_frame is not None and captured_masks is not None and len(captured_masks) > 0:
                    # Create directory for this capture
                    save_dir = f"capture_{timestamp}"
                    os.makedirs(save_dir, exist_ok=True)

                    # Save original captured frame
                    cv2.imwrite(os.path.join(save_dir, "original.png"), captured_frame)

                    # Create segmentation with bounding boxes
                    segmented_with_boxes = apply_masks_to_image(captured_frame, captured_masks, alpha=0.6, draw_boxes=True)
                    cv2.imwrite(os.path.join(save_dir, "segmented_with_boxes.png"), segmented_with_boxes)

                    # Extract and save individual segment crops
                    crops = extract_segment_crops(captured_frame, captured_masks)

                    # Save crop metadata
                    metadata = {
                        'timestamp': timestamp,
                        'num_segments': len(crops),
                        'segments': []
                    }

                    for crop_data in crops:
                        seg_id = crop_data['segment_id']

                        # Save the cropped image with mask applied
                        crop_filename = f"segment_{seg_id}_masked.png"
                        cv2.imwrite(os.path.join(save_dir, crop_filename), crop_data['masked_image'])

                        # Save the cropped image without mask
                        crop_orig_filename = f"segment_{seg_id}_original.png"
                        cv2.imwrite(os.path.join(save_dir, crop_orig_filename), crop_data['image'])

                        # Add to metadata
                        x, y, w, h = crop_data['bbox']
                        metadata['segments'].append({
                            'id': seg_id,
                            'bbox': {'x': x, 'y': y, 'width': w, 'height': h},
                            'area': int(crop_data['area']),
                            'masked_image': crop_filename,
                            'original_image': crop_orig_filename
                        })

                    # Save metadata JSON
                    with open(os.path.join(save_dir, "metadata.json"), 'w') as f:
                        json.dump(metadata, f, indent=2)

                    print(f"Saved {len(crops)} segment crops to: {save_dir}/")
                    print(f"  - segmented_with_boxes.png (with bounding boxes)")
                    print(f"  - segment_N_masked.png (individual segments)")
                    print(f"  - metadata.json (bounding box coordinates)")
                else:
                    print("No segmentation data to save. Capture a frame first!")

            elif buttons['quit'].is_clicked(x, y):
                param['quit_flag'][0] = True

    # Create buttons (positioned at bottom of display)
    button_y = 500  # Y position for buttons
    button_height = 50
    button_width = 150
    spacing = 20

    # Calculate button positions centered horizontally
    total_width = 640 * 3  # 3 panels of 640px each
    buttons_total_width = button_width * 3 + spacing * 2
    start_x = (total_width - buttons_total_width) // 2

    capture_button = Button(start_x, button_y, button_width, button_height, "CAPTURE", (0, 200, 0))
    save_button = Button(start_x + button_width + spacing, button_y, button_width, button_height, "SAVE", (200, 150, 0))
    quit_button = Button(start_x + (button_width + spacing) * 2, button_y, button_width, button_height, "QUIT", (0, 0, 200))

    buttons = {
        'capture': capture_button,
        'save': save_button,
        'quit': quit_button,
        'last_frame': None,
        'quit_flag': [False]
    }

    # Create window and set mouse callback
    window_name = 'RealSense + SAM - Capture Mode'
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback, buttons)
    
    try:
        # Trigger first segmentation
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if color_frame:
            color_image = np.asanyarray(color_frame.get_data())
            rgb_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            input_queue.put((rgb_image, time.time()))
        
        while True:
            # Get frames
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame:
                continue

            # Convert to numpy array
            color_image = np.asanyarray(color_frame.get_data())
            rgb_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)

            # Check for capture segmentation results
            if not capture_result_queue.empty():
                captured_masks, _ = capture_result_queue.get()
                if len(captured_masks) > 0 and captured_frame is not None:
                    captured_segmented = apply_masks_to_image(captured_frame, captured_masks, alpha=0.6)
                is_processing_capture = False
                print(f"Capture segmented! Found {len(captured_masks)} segments")

            # Create live feed display (left panel)
            live_display = color_image.copy()
            cv2.putText(
                live_display, "LIVE FEED", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            cv2.putText(
                live_display, f"FPS: {current_fps:.1f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
            )

            if depth_frame:
                height, width = color_image.shape[:2]
                center_x, center_y = width // 2, height // 2
                distance = depth_frame.get_distance(center_x, center_y)
                cv2.circle(live_display, (center_x, center_y), 5, (0, 255, 0), -1)
                cv2.putText(
                    live_display, f"Depth: {distance:.2f}m", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )

            # Create captured frame display (middle panel)
            if captured_frame is not None:
                captured_display = captured_frame.copy()
                cv2.putText(
                    captured_display, "CAPTURED", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                )
            else:
                # Show placeholder when no capture yet
                captured_display = np.zeros_like(color_image)
                cv2.putText(
                    captured_display, "No capture yet", (150, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2
                )
                cv2.putText(
                    captured_display, "Click CAPTURE", (160, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 1
                )

            # Create segmentation display (right panel)
            if captured_segmented is not None:
                segmentation_display = captured_segmented.copy()
                cv2.putText(
                    segmentation_display, "SEGMENTATION", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                )
                if captured_masks is not None:
                    cv2.putText(
                        segmentation_display, f"Segments: {len(captured_masks)}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )
            else:
                # Show placeholder or processing message
                segmentation_display = np.zeros_like(color_image)
                if captured_frame is not None and captured_segmented is None:
                    cv2.putText(
                        segmentation_display, "Processing...", (150, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
                    )
                else:
                    cv2.putText(
                        segmentation_display, "No segmentation", (130, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2
                    )

            # Stack images side by side (3 panels)
            combined = np.hstack((live_display, captured_display, segmentation_display))

            # Add space at bottom for buttons
            button_panel_height = 80
            height, width = combined.shape[:2]
            combined_with_buttons = np.zeros((height + button_panel_height, width, 3), dtype=np.uint8)
            combined_with_buttons[:height, :] = combined
            combined_with_buttons[height:, :] = (40, 40, 40)  # Dark gray background for button area

            # Update button hover states
            capture_button.update_hover(mouse_x, mouse_y)
            save_button.update_hover(mouse_x, mouse_y)
            quit_button.update_hover(mouse_x, mouse_y)

            # Draw buttons
            capture_button.draw(combined_with_buttons)
            save_button.draw(combined_with_buttons)
            quit_button.draw(combined_with_buttons)

            # Show processing indicator on capture button if processing
            if is_processing_capture:
                cv2.putText(
                    combined_with_buttons, "PROCESSING...",
                    (capture_button.x + 10, capture_button.y + capture_button.height + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
                )

            # Store current frame for save button
            buttons['last_frame'] = combined_with_buttons

            # Calculate FPS
            fps_counter += 1
            if time.time() - fps_time > 1.0:
                current_fps = fps_counter / (time.time() - fps_time)
                fps_counter = 0
                fps_time = time.time()

            # Show combined image
            cv2.imshow(window_name, combined_with_buttons)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or buttons['quit_flag'][0]:
                print("\nQuitting...")
                break
            elif key == ord('c'):
                # Capture current frame (keyboard shortcut)
                if not is_processing_capture:
                    print("Capturing frame...")
                    captured_frame = color_image.copy()
                    captured_segmented = None
                    is_processing_capture = True
                    capture_queue.put((rgb_image, time.time()))
                else:
                    print("Already processing a capture, please wait...")
            elif key == ord('s'):
                # Save (keyboard shortcut)
                timestamp = int(time.time())

                # Save the main view
                main_filename = f"capture_view_{timestamp}.png"
                cv2.imwrite(main_filename, combined_with_buttons)
                print(f"\nSaved main view to: {main_filename}")

                # If we have captured frame and masks, save with bounding boxes and crops
                if captured_frame is not None and captured_masks is not None and len(captured_masks) > 0:
                    # Create directory for this capture
                    save_dir = f"capture_{timestamp}"
                    os.makedirs(save_dir, exist_ok=True)

                    # Save original captured frame
                    cv2.imwrite(os.path.join(save_dir, "original.png"), captured_frame)

                    # Create segmentation with bounding boxes
                    segmented_with_boxes = apply_masks_to_image(captured_frame, captured_masks, alpha=0.6, draw_boxes=True)
                    cv2.imwrite(os.path.join(save_dir, "segmented_with_boxes.png"), segmented_with_boxes)

                    # Extract and save individual segment crops
                    crops = extract_segment_crops(captured_frame, captured_masks)

                    # Save crop metadata
                    metadata = {
                        'timestamp': timestamp,
                        'num_segments': len(crops),
                        'segments': []
                    }

                    for crop_data in crops:
                        seg_id = crop_data['segment_id']

                        # Save the cropped image with mask applied
                        crop_filename = f"segment_{seg_id}_masked.png"
                        cv2.imwrite(os.path.join(save_dir, crop_filename), crop_data['masked_image'])

                        # Save the cropped image without mask
                        crop_orig_filename = f"segment_{seg_id}_original.png"
                        cv2.imwrite(os.path.join(save_dir, crop_orig_filename), crop_data['image'])

                        # Add to metadata
                        x, y, w, h = crop_data['bbox']
                        metadata['segments'].append({
                            'id': seg_id,
                            'bbox': {'x': x, 'y': y, 'width': w, 'height': h},
                            'area': int(crop_data['area']),
                            'masked_image': crop_filename,
                            'original_image': crop_orig_filename
                        })

                    # Save metadata JSON
                    with open(os.path.join(save_dir, "metadata.json"), 'w') as f:
                        json.dump(metadata, f, indent=2)

                    print(f"Saved {len(crops)} segment crops to: {save_dir}/")
                    print(f"  - segmented_with_boxes.png (with bounding boxes)")
                    print(f"  - segment_N_masked.png (individual segments)")
                    print(f"  - metadata.json (bounding box coordinates)")
                else:
                    print("No segmentation data to save. Capture a frame first!")
                
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("Camera stopped.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure you have installed:")
        print("  pip install pyrealsense2 opencv-python torch torchvision")
        print("  pip install git+https://github.com/facebookresearch/segment-anything.git")
        print("\nAnd download the SAM checkpoint:")
        print("  wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth")