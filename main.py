import os
import glob
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import pickle
import pandas as pd
from datetime import datetime
from collections import defaultdict
import copy
# import datetime
import time
import numpy as np
import cv2
# from matplotlib import pyplot as plt
# import matplotlib
# matplotlib.use('TkAgg')
from pathlib import Path
from ultralytics import YOLO
import gdown
import params_links

import math
from collections import defaultdict

# pixel-per-frame → pixel-per-second anomaly thresholds
SPEED_THRESHOLDS = {
    'grass_anomaly.mp4': 80,
    'concrete_anomaly.mp4': 60,
    'hall_anomaly.mp4': 100,
    # add more as needed…
}


# In main.py
# ADD THIS NEW FUNCTION

def build_combined_routine_map(training_videos_list, out_pkl_name='routine_map.pkl'):
    """
    Processes a list of routine videos to build and save a single, combined routine map.
    """
    print(f"Building a combined routine map from {len(training_videos_list)} videos.")
    combined_routine_map = None

    # Get the video dimensions from the first video to initialize the map
    if training_videos_list:
        cap = cv2.VideoCapture(training_videos_list[0])
        if cap.isOpened():
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            combined_routine_map = np.zeros((h, w), dtype=np.float32)
        cap.release()

    if combined_routine_map is None:
        print("Error: Could not read the first training video to get dimensions.")
        return

    # Loop through each training video
    for video_path in training_videos_list:
        print(f"Processing routine video: {video_path}")

        # Initialize the system for this video
        _, results, _, frame_counter, _ = init_system(video_path)
        h, w = combined_routine_map.shape

        for result in results:
            next(results, None)  # Advance generator

            bboxes, labels, confidences = detect_objects(result)
            tracked_objects = track_objects(result, bboxes, labels, confidences, {})

            # Update the *single, combined* routine map
            combined_routine_map, _ = build_detections_and_routine_map(
                tracked_objects, combined_routine_map, w, h
            )

    # Save the final combined map
    print(f"Saving the combined routine map to {out_pkl_name}")
    with open(out_pkl_name, 'wb') as f:
        pickle.dump(combined_routine_map, f)
# --------------------------------- Lab 4 ---------------------------------------------------------------------------
def build_detections_and_routine_map(tracked_objects=None, routine_map=None, width=None, height=None):
    # Initialize detection_frame as a black frame with the video dimensions
    detection_frame = np.zeros((height, width, 3), dtype=np.uint8)  # Assuming 3 channels for color video

    # go over all the tracked objects and:
    if tracked_objects:
        for track_id, data in tracked_objects.items():
            # extract the x_upper_left, y_upper_left, x_lower_right, y_lower_right from the tracked_objects dictionary bbox key
            x1, y1, x2, y2 = data['bbox']

            # calculate w and h
            w = x2 - x1
            h = y2 - y1

            # Ensure coordinates are within frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)

            if w > 0 and h > 0:  # Proceed only if width and height are positive
                # set the current detection as np.ones by the size w,h (white rectangle)
                detection = np.ones((h, w, 3), dtype=np.uint8) * 255  # White detection for visibility

                # create the detection frame by adding the detection at location x,y
                # Ensure slicing uses valid coordinates
                detection_frame[y1:y2, x1:x2] = detection

                # create the routine map frame by adding the detection at location x,y
                # Assuming routine_map is float, add 1.0 where detection occurs
                if routine_map is not None:
                    # Ensure routine_map has 3 channels if detection has 3
                    routine_map[y1:y2, x1:x2] += 1.0  # Increment routine map

    return routine_map, detection_frame


# --------------------------------- Lab 4 ---------------------------------------------------------------------------

# ---------------------------------------------------------lab3---------------------------------------------------

# ---------------------------------------------------------lab3---------------------------------------------------
def run_main_routine_loop(video_path=None, display=False, out_video_name=None, out_heatmap_name=None, **kwargs):
    """
    1) Initialize the pipeline (CSV logging, frame generator, track output paths, etc.)
    2) For each frame:
         - detect & track objects
         - build an accumulating "routine map"
         - write out a detection-only video (object_detection.mp4)
    3) Dump the final routine_map to disk (routine_map.pkl)
    """
    # 1) init
    csv_filename, results, bbox_path, frame_counter, csv_header = init_system(video_path)

    # Placeholders
    routine_map = None
    video_writer = None

    # decide filenames (allow override via args)
    vid_name = out_video_name or 'object_detection.mp4'
    pkl_name = out_heatmap_name or 'routine_map.pkl'

    for result in results:
        # keep track of frame count
        frame_counter += 1

        # Advance the generator once (to skip second yield, if your init_system loop yields twice per frame)
        next(results, None)

        # On first frame only:
        if frame_counter == 1:
            # save a snapshot background
            cv2.imwrite('background.png', result.orig_img)

            h, w, _ = result.orig_img.shape
            # initialize the floating‑point "routine map"
            routine_map = np.zeros((h, w), dtype=np.float32)

            # set up video writer for detection‑only output
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = 30
            video_writer = cv2.VideoWriter(vid_name, fourcc, fps, (w, h))

        # 2) run detection
        bboxes, labels, confidences = detect_objects(result)

        # 3) run your tracker
        tracked_objects = track_objects(
            result,
            bboxes,
            labels,
            confidences,
            tracked_objects={},
            bbox_path=bbox_path
        )

        # 4) update routine map & get a pure‑detection visualization frame
        routine_map, detection_frame = build_detections_and_routine_map(
            tracked_objects, routine_map, w, h
        )

        # 5) optionally preview
        if display:
            cv2.imshow('Original Frame', result.plot())
            cv2.imshow('Detection Frame', detection_frame)
            norm = cv2.normalize(routine_map, None, 0, 255, cv2.NORM_MINMAX)
            cmap = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_JET)
            cv2.imshow('Routine Map', cmap)

        # 6) write the detection_frame to disk
        if detection_frame is not None and video_writer is not None:
            # ensure uint8 & 3‑channel
            df = detection_frame
            if df.dtype != np.uint8:
                if df.max() <= 1.0 and df.min() >= 0.0:
                    df = (df * 255).astype(np.uint8)
                else:
                    df = df.astype(np.uint8)
            if df.ndim == 2:
                df = cv2.cvtColor(df, cv2.COLOR_GRAY2BGR)
            elif df.shape[2] == 1:
                df = cv2.cvtColor(df, cv2.COLOR_GRAY2BGR)

            video_writer.write(df)

        # break early if requested
        if display and (cv2.waitKey(1) & 0xFF) == ord('q'):
            break

    # 7) dump the final routine_map
    with open(pkl_name, 'wb') as f:
        pickle.dump(routine_map, f)

    # 8) cleanup
    if video_writer:
        video_writer.release()
    if display:
        cv2.destroyAllWindows()


    # --------------------------------- Lab 4 ---------------------------------------------------------------------------


# ------------------------------------------------------- Lab 5 -----------------------------------------------------

def anomaly_detection(tracked_objects=None, routine_map=None, result=None, height=None, width=None, out=None):
    # Create probability map (normalized routine map by dividing each pixel by its maximum global value)

    probability_map = routine_map / np.max(routine_map)

    if np.max(routine_map) == 0:
        probability_map = np.zeros_like(routine_map)
    else:
        probability_map = routine_map / np.max(routine_map)

    # initialize the current_frame_detections as a zeros frame
    _, detection_frame = build_detections_and_routine_map(tracked_objects, routine_map, width, height)

    # create prediction_map as a multiplication between normalized motion frame and probability map

    gray_detection = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2GRAY)
    normalized_detection = gray_detection.astype(np.float32) / 255.0
    prediction_map = normalized_detection * probability_map

    # set pixel to 1 if prediction_map is equal to zero

    prediction_map[prediction_map == 0] = 1.0

    # create log_likelihood_map by the following formula 10*logarithm(prediction map)

    log_likelihood_map = 10 * np.log(prediction_map)

    # perform noise removal by morphological filters kernel_size_open = (3, 3) kernel_size_close = (10, 10)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))

    opened_map = cv2.morphologyEx(log_likelihood_map, cv2.MORPH_OPEN, kernel_open)
    closed_map = cv2.morphologyEx(opened_map, cv2.MORPH_CLOSE, kernel_close)

    # go over all the tracked objects keys and for each key perform the following:
    for track_object_index, data in tracked_objects.items():
        # extract bounding box data

        x1, y1, x2, y2 = data['bbox']
        score_region = closed_map[y1:y2, x1:x2]

        # calculate score as the mean score inside the bounding box
        mean_score = np.mean(score_region) if score_region.size > 0 else 0.0

        # add the score to the tracked objects
        tracked_objects[track_object_index]['score'] = mean_score

    # perform threshold on the log_likelihood_map (smaller than 2) equal to zero

    thresholded_map = np.where(closed_map < 2, 0, closed_map)

    # create output frame by setting each pixel larger than zero to 255 and as uint8

    output_frame = np.where(thresholded_map > 0, 255, 0).astype(np.uint8)
    output_frame = cv2.cvtColor(output_frame, cv2.COLOR_GRAY2BGR)

    # write output video frame
    if out is not None:
        out.write(output_frame)

    # show results  # keep in comment for github
    # cv2.imshow('Frame', result.plot())
    # cv2.imshow('anomaly frame', output_frame)

    return tracked_objects
def detect_speed_anomaly(tracked_objects, prev_positions, fps=30):
    """
    For each track in the current frame:
      - compute centroid displacement from prev_positions
      - compute speed = displacement * fps
      - write speed→score, and speed>threshold→tag
    Returns the updated tracked_objects.
    """
    for track_id, data in tracked_objects.items():
        x1,y1,x2,y2 = data['bbox']
        cx, cy = (x1+x2)/2, (y1+y2)/2

        prev = prev_positions.get(track_id)
        if prev is not None:
            dx, dy = cx - prev[0], cy - prev[1]
            speed = math.hypot(dx, dy) * fps
        else:
            speed = 0.0

        data['score'] = speed
        data['tag'] = 1.0 if speed > SPEED_THRESHOLDS.get(os.path.basename(data.get('video_name','')), float('inf')) else 0.0

        prev_positions[track_id] = (cx, cy)

    return tracked_objects


def run_main_anomaly_loop(video_path=None, routine_map=None, mode='likelihood', out_video_name=None):
    """
    Runs anomaly detection on `video_path`.
    This function is backwards-compatible. If `routine_map` is not provided,
    it will attempt to load 'routine_map.pkl' from the disk for legacy tests.
    """
    # ==================== COMPATIBILITY SHIM ====================
    # This block handles calls from older test files that don't pass a routine_map.
    if mode == 'likelihood' and routine_map is None:
        print("Warning: routine_map not provided. Attempting to load 'routine_map.pkl' for legacy compatibility...")
        default_map_path = 'routine_map.pkl'
        if os.path.exists(default_map_path):
            with open(default_map_path, 'rb') as f:
                routine_map = pickle.load(f)
            print("Successfully loaded 'routine_map.pkl' from disk.")
        else:
            # If the fallback fails, we must exit.
            print(f"Error: A routine_map was not provided AND '{default_map_path}' was not found.")
            return
    # =============================================================

    # --- Initialization ---
    csv_filename, results, bbox_path, frame_counter, csv_header = init_system(video_path)

    # For speed mode, track previous centroids per object
    prev_positions = defaultdict(tuple) if mode == 'speed' else None
    current_video = os.path.basename(video_path)

    video_writer_ptr = None
    fps = 30

    # Get video dimensions
    height, width = None, None
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()

    if height is None or width is None:
        print(f"Error: Could not read video properties for {video_path}")
        return

    # --- Main Processing Loop ---
    for result in results:
        tracked_objects = defaultdict(dict)
        try:
            next(results)
            frame_counter += 1
        except StopIteration:
            break
        except Exception as e:
            print(f"Error during result iteration: {e}")
            break

        if frame_counter == 1:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_filename = out_video_name or (
                'anomaly_detection.mp4' if mode == 'likelihood' else f'anomaly_{current_video}')
            video_writer_ptr = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))

        bboxes, labels, confidences = detect_objects(result=result)
        tracked_objects = track_objects(
            result=result, bboxes=bboxes, labels=labels, confidences=confidences,
            tracked_objects=tracked_objects, bbox_path=bbox_path, save_bbox_images=True
        )

        for obj in tracked_objects.values():
            obj['video_name'] = current_video

        # --- Anomaly Detection Step ---
        if mode == 'likelihood':
            tracked_objects = anomaly_detection(
                tracked_objects=tracked_objects, routine_map=routine_map, result=result,
                height=height, width=width, out=video_writer_ptr
            )
        else:  # speed mode
            tracked_objects = detect_speed_anomaly(tracked_objects, prev_positions, fps)

        if tracked_objects:
            df_frame = pd.DataFrame(list(tracked_objects.values()))
            for col in csv_header:
                if col not in df_frame.columns:
                    df_frame[col] = None
            df_frame = df_frame[csv_header]
            df_frame.to_csv(csv_filename, mode='a', header=False, index=False)

    if video_writer_ptr is not None:
        video_writer_ptr.release()
# --------------------------------- Lab 5 ---------------------------------------------------------------------------


def download_missing_video_files(video_link=None,
                                 video_name_routine=None):
    if not os.path.exists(video_name_routine):
        gdown.download(video_link, video_name_routine)
    pass


# --------------------------------- Lab 3 ---------------------------------------------------------------------------
def detect_objects(result=None):
    bboxes = []  # please !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line to Extract bounding box coordinates (x,y,x,y) as a list of integers from results
    # extract labels, and confidences
    labels = []  # please !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line labels are the cls field inside boxes
    confidences = []  # please !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line confidence is the conf field

    if result.boxes is not None:
        for box in result.boxes:
            xyxy = box.xyxy.cpu().numpy().astype(int)[0]  # [x1, y1, x2, y2]
            label = int(box.cls.cpu().numpy()[0])
            confidence = float(box.conf.cpu().numpy()[0])

            bboxes.append(xyxy.tolist())
            labels.append(label)
            confidences.append(confidence)

    return bboxes, labels, confidences


def track_objects(result=None, bboxes=None, labels=None, confidences=None, tracked_objects=None, bbox_path=None,
                  save_bbox_images=False):
    # extract the current_ids from the result,boxes.id only if its not None else currnet_id = -1
    track_ids = result.boxes.id.numpy() if result.boxes.id is not None else [-1] * len(bboxes)

    # go over all the bboxes and:
    for i, bbox in enumerate(bboxes):

        # extract x_upper_left, y_upper_left, x_lower_right, y_lower_right from the bounding box as numpy to list
        x1, y1, x2, y2 = bbox

        # Extract tracked object information (track_id, object_name, time_date, confidence)
        track_id = track_ids[i]
        label_id = labels[i]
        object_name = result.names[label_id]
        confidence = confidences[i]
        time_date = datetime.now().strftime('%Y%m%d_%H%M%S')

        # crop the bounding box from the frame

        cropped_img = result.orig_img[y1:y2, x1:x2]

        # resize the bounding box to 72X72 pixels

        resized_img = cv2.resize(cropped_img, (72, 72))

        if save_bbox_images:
            # bounding box image name is the track_id_time_date.jpg
            filename = f"{track_id}_{time_date}.jpg"

            # Save bounding box image to the bbox_path
            bbox_image_path = os.path.join(bbox_path, filename)
            cv2.imwrite(bbox_image_path, resized_img)
        else:
            # bbox_image_path equals empty string
            bbox_image_path = ""

        # Add tracked track_id, object_name, time_date, bbox_image_path confidence to a tracked_objects dictionary with the track_id as its key
        tracked_objects[track_id] = {
            'bbox': [x1, y1, x2, y2],
            'track_id': track_id,
            'object_name': object_name,
            'time_date': time_date,
            'bbox_image_path': bbox_image_path,
            'confidence': confidence,
            'tag': 0.0  # Changed from None to 0.0
        }

    return tracked_objects


def init_system(video_path=None):
    # Initialize YOLOv8 model - name it "model" put in the weights of yolov8n.pt
    model = YOLO('yolov8n.pt')

    # set the results to be the model.track of the video_path with setting stream param to true
    results = model.track(video_path, stream=True)

    # set path for the bounding box images as ./bbox_images
    bbox_path = './bbox_images'

    # if bbox_path doesn't exists (using os.path.exists) then create bbox_path using os.path makeing dir
    if not os.path.exists(bbox_path):
        os.makedirs(bbox_path)

    ######################## tracker + detector + recognizer #############################
    csv_filename = 'tracked_objects.csv'  # !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line csv file name is tracked_objects.csv

    # if csv file exists then delete it (use os.path.exists and os.remove)

    if os.path.exists(csv_filename):
        os.remove(csv_filename)

    # create a list of csv_header with the following  'bbox', 'track_id', 'object_name', 'time_date',
    # 'bbox_image_path', 'confidence', 'score'

    csv_header = ['bbox', 'track_id', 'object_name', 'time_date', 'bbox_image_path', 'confidence', 'score', 'tag']

    # Create a csv using pandas dataframe to_csv function, set the column names to be the csv_header list index False
    df = pd.DataFrame(columns=csv_header)
    df.to_csv(csv_filename, index=False)

    # set the frame_counter to zero
    frame_counter = 0

    return csv_filename, results, bbox_path, frame_counter, csv_header


# ---------------------------------------------------------lab3---------------------------------------------------


# --------------------------------- Lab 2 -----------------------------------------
# define a function named hello_world
def hello_world():
    # (3)
    # print "hello world!"
    print("Hello World!")


# (4) go to the git repo and find the problem!!!

# (5)change the code such that you will get 100 in your grade!
# --------------------------------- Lab 2 -----------------------------------------
if __name__ == "__main__":

    # =====================================================================
    # == WORKFLOW 1: PROCESS THE LOCAL AVENUE DATASET
    # =====================================================================
    print("--- Starting Workflow 1: Processing Local Avenue Dataset ---")
    # ... (The Avenue workflow code from the previous step)
    avenue_training_videos = sorted(glob.glob('datasets/Avenue/training_videos/*.avi'))
    ROUTINE_MAP_FILE_AVENUE = 'avenue_routine_map.pkl'
    if not avenue_training_videos:
        print("Warning: No training videos found for Avenue. Skipping.")
    else:
        # Build Map
        if not os.path.exists(ROUTINE_MAP_FILE_AVENUE):
            build_combined_routine_map(avenue_training_videos, ROUTINE_MAP_FILE_AVENUE)
        else:
            print(f"Found existing Avenue routine map: {ROUTINE_MAP_FILE_AVENUE}.")
        # Run Anomaly Detection
        if os.path.exists(ROUTINE_MAP_FILE_AVENUE):
            with open(ROUTINE_MAP_FILE_AVENUE, 'rb') as f:
                avenue_routine_map = pickle.load(f)
            testing_videos = sorted(glob.glob('datasets/Avenue/testing_videos/*.avi'))
            results_dir = 'results_avenue'
            if not os.path.exists(results_dir): os.makedirs(results_dir)
            for video_path in testing_videos:
                base_name = os.path.basename(video_path)
                output_name = os.path.join(results_dir, f"anomaly_detection_{base_name}")
                run_main_anomaly_loop(video_path, avenue_routine_map, 'likelihood', output_name)
            print(f"--- Avenue processing complete. Check '{results_dir}' folder. ---")

    # =====================================================================
    # == WORKFLOW 2: PROCESS THE LOCAL UCSD Ped2 DATASET
    # =====================================================================
    print("\n\n--- Starting Workflow 2: Processing Local UCSD Ped2 Dataset ---")
    ucsd_training_videos = sorted(glob.glob('datasets/UCSD_ped2/training_videos/*.mp4'))
    ROUTINE_MAP_FILE_UCSD = 'ucsd_ped2_routine_map.pkl'

    if not ucsd_training_videos:
        print("Warning: No training videos found for UCSD Ped2. Skipping.")
    else:
        # Build Map
        if not os.path.exists(ROUTINE_MAP_FILE_UCSD):
            build_combined_routine_map(ucsd_training_videos, ROUTINE_MAP_FILE_UCSD)
        else:
            print(f"Found existing UCSD Ped2 routine map: {ROUTINE_MAP_FILE_UCSD}.")
        # Run Anomaly Detection
        if os.path.exists(ROUTINE_MAP_FILE_UCSD):
            with open(ROUTINE_MAP_FILE_UCSD, 'rb') as f:
                ucsd_routine_map = pickle.load(f)
            testing_videos = sorted(glob.glob('datasets/UCSD_ped2/testing_videos/*.mp4'))
            results_dir = 'results_ucsd_ped2'
            if not os.path.exists(results_dir): os.makedirs(results_dir)
            for video_path in testing_videos:
                base_name = os.path.basename(video_path)
                output_name = os.path.join(results_dir, f"anomaly_detection_{base_name}")
                run_main_anomaly_loop(video_path, ucsd_routine_map, 'likelihood', output_name)
            print(f"--- UCSD Ped2 processing complete. Check '{results_dir}' folder. ---")

    # =====================================================================
    # == WORKFLOW 3: ORIGINAL DOWNLOADABLE DATASETS
    # =====================================================================
    print("\n\n--- Starting Workflow 3: Processing Original Downloadable Datasets ---")
    current_directory = os.getcwd()

    # --- Part 3A: Handle the special test1.mp4 'likelihood' case ---
    print("\n--- Processing special case: test1.mp4 ---")

    # Step 1: Download and build the routine map from 'routine_frame.mp4'
    routine_name_special = 'routine_frame.mp4'
    routine_path_special = os.path.join(current_directory, routine_name_special)
    download_missing_video_files(video_link=params_links.routine_frame_link(), video_name_routine=routine_path_special)

    # This creates the 'routine_map.pkl' needed for the next step
    run_main_routine_loop(video_path=routine_path_special, display=False,
                          out_video_name='object_detection_routine_frame.mp4')

    # Step 2: Load the map that was just created
    routine_map_special = None
    if os.path.exists('routine_map.pkl'):
        with open('routine_map.pkl', 'rb') as f:
            routine_map_special = pickle.load(f)

    # Step 3: Download and run anomaly detection on 'test1.mp4'
    anomaly_name_special = 'test1.mp4'
    anomaly_path_special = os.path.join(current_directory, anomaly_name_special)
    download_missing_video_files(video_link=params_links.test1_link(), video_name_routine=anomaly_path_special)

    run_main_anomaly_loop(
        video_path=anomaly_path_special,
        routine_map=routine_map_special,
        mode='likelihood',
        out_video_name=f'anomaly_detection_{os.path.splitext(anomaly_name_special)[0]}.mp4'
    )

    # --- Part 3B: Loop through the remaining 'speed' based datasets ---
    print("\n--- Processing speed-based datasets ---")

    # The list now only contains the speed-based datasets
    speed_datasets = [
        ('grass_routine.mp4', params_links.grass_routine_link(), 'grass_anomaly.mp4', params_links.grass_anomaly_link(),
         'speed'),
        ('concrete_routine.mp4', params_links.concrete_routine_link(), 'concrete_anomaly.mp4',
         params_links.concrete_anomaly_link(), 'speed'),
        ('hall_routine.mp4', params_links.hall_routine_link(), 'hall_anomaly.mp4', params_links.hall_anomaly_link(),
         'speed'),
    ]

    for routine_name, routine_link, anomaly_name, anomaly_link, mode in speed_datasets:
        print(f"\n--- Processing dataset: {anomaly_name} ---")
        anomaly_path = os.path.join(current_directory, anomaly_name)
        download_missing_video_files(video_link=anomaly_link, video_name_routine=anomaly_path)

        # For speed mode, we don't use a routine map, so we can pass None
        run_main_anomaly_loop(
            video_path=anomaly_path,
            routine_map=None,  # Not needed for speed mode
            mode=mode,
            out_video_name=f'anomaly_detection_{os.path.splitext(anomaly_name)[0]}.mp4'
        )

    print("\n--- All workflows complete. ---")