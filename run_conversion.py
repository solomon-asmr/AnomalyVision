# In run_conversion.py
import os
import glob
from convert_utils import frames_to_video


def batch_convert_nested_folders(input_parent_dir, output_parent_dir, fps=25):
    """
    Finds all subdirectories in input_parent_dir, and converts each one
    into a video in the output_parent_dir.
    """
    if not os.path.exists(output_parent_dir):
        os.makedirs(output_parent_dir)
        print(f"Created directory: {output_parent_dir}")

    # Get all the subdirectories (e.g., 'Test001', 'Train001')
    frame_folders = sorted([f.path for f in os.scandir(input_parent_dir) if f.is_dir()])

    print(f"Found {len(frame_folders)} folders to convert in {input_parent_dir}...")

    for folder_path in frame_folders:
        folder_name = os.path.basename(folder_path)
        output_video_file = os.path.join(output_parent_dir, f"{folder_name}.mp4")

        if not os.path.exists(output_video_file):
            print(f"  -> Converting {folder_name} to {output_video_file}")
            frames_to_video(
                input_dir=folder_path,
                output_file=output_video_file,
                fps=fps
            )
        else:
            print(f"  -> Skipping {folder_name}, video already exists.")


if __name__ == "__main__":
    # --- Define paths for UCSD Ped2 dataset ---
    ucsd_train_frames_path = 'datasets/UCSD_ped2/Train'
    ucsd_test_frames_path = 'datasets/UCSD_ped2/Test'

    ucsd_train_videos_path = 'datasets/UCSD_ped2/training_videos'
    ucsd_test_videos_path = 'datasets/UCSD_ped2/testing_videos'

    # --- Run the conversion for both training and testing sets ---
    print("--- Starting UCSD Ped2 Training Video Conversion ---")
    batch_convert_nested_folders(ucsd_train_frames_path, ucsd_train_videos_path)

    print("\n--- Starting UCSD Ped2 Testing Video Conversion ---")
    batch_convert_nested_folders(ucsd_test_frames_path, ucsd_test_videos_path)

    print("\n--- All conversions complete! ---")