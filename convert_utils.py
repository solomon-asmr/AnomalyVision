# In convert_utils.py
import os
import cv2
import glob


def frames_to_video(input_dir, output_file, fps):
    """
    Converts a directory of sorted image frames into a single video file.
    """
    # Get a sorted list of image files (handles .tif, .jpg, .png)
    image_files = sorted(glob.glob(os.path.join(input_dir, '*.tif')))
    if not image_files:
        image_files = sorted(glob.glob(os.path.join(input_dir, '*.jpg')))
    if not image_files:
        image_files = sorted(glob.glob(os.path.join(input_dir, '*.png')))

    if not image_files:
        print(f"No image frames found in {input_dir}")
        return

    # Read the first image to get frame dimensions
    first_frame = cv2.imread(image_files[0])
    if first_frame is None:
        print(f"Could not read the first frame: {image_files[0]}")
        return
    height, width, _ = first_frame.shape

    # Initialize the video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    if not video_writer.isOpened():
        print(f"Error: Could not open video writer for {output_file}")
        return

    # Write each frame to the video
    for image_file in image_files:
        frame = cv2.imread(image_file)
        if frame is not None:
            video_writer.write(frame)

    video_writer.release()