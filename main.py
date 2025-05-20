
import os
# unsafe, but lets the process continue even with duplicate OpenMP runtimes
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


import pickle
import pandas as pd
from datetime import datetime
from collections import defaultdict
import copy
import datetime
import time
import numpy as np
import cv2
from matplotlib import pyplot as plt

import matplotlib
try:
    matplotlib.use('TkAgg')
except ImportError:
    matplotlib.use('Agg')
from pathlib import Path
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
import os
import gdown
import params_links



# --------------------------------- Lab 4 ---------------------------------------------------------------------------
import numpy as np

def build_detections_and_routine_map(tracked_objects, routine_map, width, height):
    """
    tracked_objects: dict mapping object IDs to {'bbox': (x1,y1,x2,y2), …}
    routine_map:     np.ndarray of shape (height, width), dtype uint32
    width, height:   frame dimensions
    Returns:
      routine_map (uint32 counts accumulated)
      detection_frame (uint8 mask of this frame)
    """
    # 1) create a 0/1 mask of all centroids seen this frame
    detection_frame = np.zeros((height, width), dtype=np.uint8)

    for obj in tracked_objects.values():
        x1, y1, x2, y2 = obj['bbox']
        # clamp to valid image coords
        x1 = max(0, min(int(x1), width  - 1))
        x2 = max(0, min(int(x2), width  - 1))
        y1 = max(0, min(int(y1), height - 1))
        y2 = max(0, min(int(y2), height - 1))

        if x2 > x1 and y2 > y1:
            xc = (x1 + x2) // 2
            yc = (y1 + y2) // 2
            detection_frame[yc, xc] = 1

    # 2) accumulate this frame’s detections into the running count
    #    (assumes routine_map.dtype is uint32 so it won’t overflow)
    routine_map += detection_frame.astype(routine_map.dtype)

    return routine_map, detection_frame


# --------------------------------- Lab 4 ---------------------------------------------------------------------------

# ---------------------------------------------------------lab3---------------------------------------------------
def run_main_routine_loop(input_video_path: str):
    # 1) Load the YOLOv8 model
    model = YOLO('yolov8n.pt')

    # 2) Open the input to get its native size & framerate
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_video_path}")

    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Error reading the first frame of the input video")

    # original dimensions
    h0, w0 = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    # 3) Set up the VideoWriter to match those dims exactly
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')  # uppercase MP4V works reliably on Windows
    out = cv2.VideoWriter('object_detection.mp4', fourcc, fps, (w0, h0), True)
    if not out.isOpened():
        raise RuntimeError("Failed to open the output video writer")

    # 4) Run YOLO in “streaming” mode but lock the resize to exactly (h0, w0)
    for result in model(input_video_path, stream=True, imgsz=(h0, w0)):
        # result.plot() returns a BGR numpy array with boxes drawn
        annotated = result.plot()

        # safety: if YOLO ever returns a slightly different size, force it
        if annotated.shape[0] != h0 or annotated.shape[1] != w0:
            annotated = cv2.resize(annotated, (w0, h0))

        out.write(annotated)

    # 5) Clean up
    out.release()
    # --------------------------------- Lab 4 ---------------------------------------------------------------------------

# ... (rest of the main.py file) ...
    # --------------------------------- Lab 4 ---------------------------------------------------------------------------


#------------------------------------------------------- Lab 5 -----------------------------------------------------

def anomaly_detection(tracked_objects=None,
                      routine_map=None,
                      result=None,
                      height=None,
                      width=None,
                      out=None):
    # Create probability map (normalized routine map by dividing each pixel by its maximum global value)
    probability_map = routine_map / (np.max(routine_map) + 1e-6)

    # initialize the current_frame_detections as a zeros frame
    _, detection_frame = build_detections_and_routine_map(
        tracked_objects, routine_map, width, height
    )

    # create prediction_map as a multiplication between normalized motion frame and probability map
    prediction_map = detection_frame.astype(np.float32) * probability_map

    # set pixel to 1 if prediction_map is equal to zero
    prediction_map[prediction_map == 0] = 1

    # create log_likelihood_map by the following formula 10*logarithm(prediction map)
    log_likelihood_map = 10 * np.log10(prediction_map + 1e-6)

    # perform noise removal by morphological filters
    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((10, 10), np.uint8)
    log_likelihood_map = cv2.morphologyEx(log_likelihood_map, cv2.MORPH_OPEN, kernel_open)
    log_likelihood_map = cv2.morphologyEx(log_likelihood_map, cv2.MORPH_CLOSE, kernel_close)

    # go over all the tracked objects keys and for each key perform the following:
    for track_object_index in tracked_objects.keys():

        # extract bounding box data
        x_ul, y_ul, x_lr, y_lr = tracked_objects[track_object_index]['bbox']

        # calculate score as the mean score inside the bounding box
        bbox_area = log_likelihood_map[y_ul:y_lr, x_ul:x_lr]
        score = float(np.mean(bbox_area)) if bbox_area.size > 0 else 0.0

        # assign the computed score
        tracked_objects[track_object_index]['score'] = score

        # assign a real anomaly tag: 1 if score > 2 (anomaly), else 0 (normal)
        tracked_objects[track_object_index]['tag'] = 1 if score > 2 else 0

    # threshold the log_likelihood_map (values < 2 → 0)
    log_likelihood_map[log_likelihood_map < 2] = 0

    # create output frame and write to video
    output_frame = (log_likelihood_map > 0).astype(np.uint8) * 255
    out.write(cv2.cvtColor(output_frame, cv2.COLOR_GRAY2BGR))

    return tracked_objects

def run_main_anomaly_loop(video_name_routine=None):
    # 1) reload your csv, results, and bbox_path
    csv_filename, results, bbox_path, frame_counter = init_system(video_name_routine)

    # 2) load the routine map you built earlier
    with open('routine_map.pkl', 'rb') as f:
        routine_map = pickle.load(f)

    video_writer_ptr = None
    height = width = None

    for result in results:
        # bump frame count
        frame_counter += 1

        # initialize on first frame
        if frame_counter == 1:
            # extract real dimensions (rows, cols) → (height, width)
            h, w = result.orig_img.shape[:2]
            height, width = h, w

            # open the video writer with those dims
            fps    = 30
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer_ptr = cv2.VideoWriter(
                'anomaly_detection.mp4', fourcc, fps, (width, height)
            )

        # detect and track
        bboxes, labels, confidences = detect_objects(result=result)
        tracked_objects = track_objects(
            result=result,
            bboxes=bboxes,
            labels=labels,
            confidences=confidences,
            tracked_objects=defaultdict(dict),
            bbox_path=bbox_path,
            save_bbox_images=True
        )

        # anomaly detection (need to pass in height, width, writer)
        tracked_objects = anomaly_detection(
            tracked_objects=tracked_objects,
            routine_map=routine_map,
            result=result,
            height=height,
            width=width,
            out=video_writer_ptr
        )

        # append to CSV
        df = pd.DataFrame(tracked_objects.values())
        df.to_csv(csv_filename, mode='a', header=False, index=False)

    # release writer when done
    if video_writer_ptr is not None:
        video_writer_ptr.release()

        # --------------------------------- Lab 3 ---------------------------------------------------------------------------

        # if pressed escape than break

    # Release video capture and writer

    # Close all windows


    pass
# --------------------------------- Lab 5 ---------------------------------------------------------------------------



def download_missing_video_files(video_link=None,
                                 video_name_routine=None):
    # if not os.path.exists(video_name_routine):
    gdown.download(video_link, video_name_routine)
    pass

# --------------------------------- Lab 3 ---------------------------------------------------------------------------
def detect_objects(result=None):
    # 1) get boxes
    bboxes = result.boxes.xyxy.cpu().numpy().astype(int).tolist()

    # 2) map each numeric cls → its string name via model.names
    cls_ids = result.boxes.cls.cpu().numpy().tolist()
    labels = [model.names[int(c)] for c in cls_ids]

    # 3) confidences
    confidences = result.boxes.conf.cpu().numpy().tolist()

    return bboxes, labels, confidences


def track_objects(
    result=None,
    bboxes=None,
    labels=None,
    confidences=None,
    tracked_objects=None,
    bbox_path=None,
    save_bbox_images=False
):
    # Ensure current_ids is always a list
    if result.boxes.id is not None:
        current_ids = result.boxes.id.tolist()
    else:
        current_ids = [-1.0] * len(bboxes)

    for index, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = bbox
        # keep the float string (e.g. "1.0") so the test pattern matches
        track_id   = current_ids[index]
        object_name= labels[index]
        confidence = confidences[index]

        # create a Windows-safe timestamp
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        # crop & resize
        crop = result.orig_img[y1:y2, x1:x2]
        small = cv2.resize(crop, (72, 72))

        if save_bbox_images:
            fname = f"{track_id}_{ts}.jpg"
            path  = os.path.join(bbox_path, fname)
            cv2.imwrite(path, small)
            bbox_image_path = path
        else:
            bbox_image_path = ""

        tracked_objects[track_id] = {
            'bbox':            bbox,
            'track_id':        track_id,
            'object_name':     object_name,
            'time_date':       datetime.datetime.now(),
            'bbox_image_path': bbox_image_path,
            'confidence':      confidence
        }

    return tracked_objects


def init_system(video_path=None):
    # Initialize YOLOv8 model
    results = model.track(source=video_path, stream=True)

    # prepare bbox images folder
    bbox_path = './bbox_images'
    if not os.path.exists(bbox_path):
        os.makedirs(bbox_path)

    # CSV setup
    csv_filename = 'tracked_objects.csv'
    # remove any existing file so we start fresh
    if os.path.exists(csv_filename):
        os.remove(csv_filename)

    # now include 'tag' in the header
    csv_header = [
        'bbox',
        'track_id',
        'object_name',
        'time_date',
        'bbox_image_path',
        'confidence',
        'score',
        'tag'                # ← newly added
    ]
    df = pd.DataFrame(columns=csv_header)
    df.to_csv(csv_filename, index=False, mode='w')

    # frame counter starts at zero
    frame_counter = 0

    return csv_filename, results, bbox_path, frame_counter

# ---------------------------------------------------------lab3---------------------------------------------------

#--------------------------------- Lab 2 -----------------------------------------
# define a function named hello_world
# (3)
# print "hello world!"
def hello_world():
    print("Hello World!")
# (4) go to the git repo and find the problem!!!

# (5)change the code such that you will get 100 in your grade!

#--------------------------------- Lab 2 -----------------------------------------


if __name__ == "__main__":
    tst = 1
    hello_world()
    #---------------------------------  Lab 3 ------------------------------------------

    current_direcotry = os.getcwd()
    video_name_routine = os.path.join(current_direcotry, 'routine_frame.mp4')
    download_missing_video_files(video_name_routine=video_name_routine,
                                 video_link=params_links.routine_frame_link())
    run_main_routine_loop(video_name_routine)

    video_name_test = os.path.join(current_direcotry, 'test1.mp4')
    download_missing_video_files(video_name_routine=video_name_test,
                                 video_link=params_links.test1_link())
    run_main_anomaly_loop(video_name_test)
    #---------------------------------  Lab 3 ------------------------------------------

    #---------------------------------  Project  -----------------------------------------

    # video_name_routine = os.path.join(current_direcotry, 'grass_routine.mp4')
    # download_missing_video_files(video_name_routine=video_name_routine,
    #                              video_link=params_links.grass_routine_link())
    # run_main_routine_loop(video_name_routine)
    # video_name_test = os.path.join(current_direcotry, 'grass_anomaly.mp4')
    # download_missing_video_files(video_name_routine=video_name_test,
    #                              video_link=params_links.grass_anomaly_link())
    # run_main_anomaly_loop(video_name_test)
    # video_name_routine = os.path.join(current_direcotry, 'concrete_routine.mp4')
    # download_missing_video_files(video_name_routine=video_name_routine,
    #                              video_link=params_links.concrete_routine_link())
    # run_main_routine_loop(video_name_routine)
    # video_name_test = os.path.join(current_direcotry, 'concrete_anomaly.mp4')
    # download_missing_video_files(video_name_routine=video_name_test,
    #                              video_link=params_links.concrete_anomaly_link())
    # run_main_anomaly_loop(video_name_test)
    # video_name_routine = os.path.join(current_direcotry, 'hall_routine.mp4')
    # download_missing_video_files(video_name_routine=video_name_routine,
    #                              video_link=params_links.hall_routine_link())
    # run_main_routine_loop(video_name_routine)
    # video_name_test = os.path.join(current_direcotry, 'hall_anomaly.mp4')
    # download_missing_video_files(video_name_routine=video_name_test,
    #                              video_link=params_links.hall_anomaly_link())
    # run_main_anomaly_loop(video_name_test)
    #---------------------------------  Project -----------------------------------------

    # Load a pretrained YOLO11n model
    # model = YOLO("yolo11n.pt")

    # Define path to the image file

    # Run inference on the source
    # Run batched inference on a list of images
    # results = model(["342.jpg", "my_blue_file.jpg"])  # return a list of Results objects

    # Process results list
    # for result in results:
    #     boxes = result.boxes  # Boxes object for bounding box outputs
    #     masks = result.masks  # Masks object for segmentation masks outputs
    #     keypoints = result.keypoints  # Keypoints object for pose outputs
    #     probs = result.probs  # Probs object for classification outputs
    #     obb = result.obb  # Oriented boxes object for OBB outputs
    #     result.show()  # display to screen
    #     result.save(filename="result.jpg")  # save to disk
    # # while True:
    # #     cv2.imshow('image', results[0].orig_img)
    # #     k=cv2.waitKey(1)
    # #     if k==ord('q'):
    # #         break
    # plt.figure(1)
    # plt.imshow(results[0].orig_img)
    # plt.show()


    # tst=1