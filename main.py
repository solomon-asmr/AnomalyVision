import os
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

def run_main_routine_loop(video_path=None, display=False):
    # initialize the csv_filename, results, bbox_path, frame_counter variables
    csv_filename, results, bbox_path, frame_counter, csv_header = init_system(video_path)

    for result in results:
        # Initialize dictionary to store tracked objects
        tracked_objects = {}

        frame_counter += 1
        next(results)

        # if first frame then
        if frame_counter == 1:
            # get the width and height from the shape of result.orig_img
            height, width, channels = result.orig_img.shape

            # save the first frame from result.orig_img as 'background.png' using cv2.imwwrite
            cv2.imwrite('background.png', result.orig_img)

            # Initialize routine routine_map as a frame of ones as size of the result.orig_img
            routine_map = np.zeros((height, width), dtype=np.float32)
            # ---------------------------------------------------------lab3---------------------------------------------------

            # --------------------------------- Lab 4 ---------------------------------------------------------------------------

            # Initialize output video writer for object_detection.mp4 width and height to be same as the video input
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec
            fps = 30
            video_writer = cv2.VideoWriter('object_detection.mp4', fourcc, fps, (width, height))
            # --------------------------------- Lab 4 ---------------------------------------------------------------------------

        # ---------------------------------------------------------lab3---------------------------------------------------

        # Detect objects
        bboxes, labels, confidences = detect_objects(result)

        # Track objects
        tracked_objects = track_objects(result, bboxes, labels, confidences, tracked_objects, bbox_path)

        # ---------------------------------------------------------lab3---------------------------------------------------

        # --------------------------------- Lab 4 ---------------------------------------------------------------------------

        # build routine map
        routine_map, detection_frame = build_detections_and_routine_map(tracked_objects, routine_map, width, height)

        if display:
            # show results (original frame, detection frame, normalized routine_map as colormap_jet  # keep in comment for github
            cv2.imshow('Original Frame', result.plot())
            cv2.imshow('Detection Frame', detection_frame)
            normalized_map = cv2.normalize(routine_map, None, 0, 255, cv2.NORM_MINMAX)
            colored_map = cv2.applyColorMap(normalized_map.astype(np.uint8), cv2.COLORMAP_JET)
            cv2.imshow('Routine Map', colored_map)

        # save detection frame to the output video

        # Ensure detection_frame is uint8 and 3 channels if needed for the writer
        if detection_frame is not None:
            # Convert to uint8 if it's not already
            if detection_frame.dtype != np.uint8:
                # Scale if necessary (e.g., if it's float 0-1)
                if detection_frame.max() <= 1.0 and detection_frame.min() >= 0.0:
                    detection_frame_uint8 = (detection_frame * 255).astype(np.uint8)
                else:
                    # Assume it just needs type conversion
                    detection_frame_uint8 = detection_frame.astype(np.uint8)
            else:
                detection_frame_uint8 = detection_frame

            # Ensure 3 channels if writer expects color
            if len(detection_frame_uint8.shape) == 2:  # Grayscale
                detection_frame_uint8 = cv2.cvtColor(detection_frame_uint8, cv2.COLOR_GRAY2BGR)
            elif detection_frame_uint8.shape[2] == 1:  # Single channel
                detection_frame_uint8 = cv2.cvtColor(detection_frame_uint8, cv2.COLOR_GRAY2BGR)

            if video_writer is not None:
                video_writer.write(detection_frame_uint8)

        # is pressed escape than break
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


    # Save routine_map.pkl
    with open('routine_map.pkl', 'wb') as f:
        pickle.dump(routine_map, f)

    # release the output video
    if 'video_writer' in locals() and video_writer is not None:
        video_writer.release()

    # Close all windows (optional, often used with imshow)
    if display:
        cv2.destroyAllWindows()
    # --------------------------------- Lab 4 ---------------------------------------------------------------------------


#------------------------------------------------------- Lab 5 -----------------------------------------------------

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


def run_main_anomaly_loop(video_name_routine=None):
    csv_filename, results, bbox_path, frame_counter, csv_header = init_system(video_name_routine)

    # !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line!!!! Read routine_map from routine_map.pkl
    with open('routine_map.pkl', 'rb') as f:
        routine_map = pickle.load(f)

    for result in results:
        # Initialize dictionary to store tracked objects
        tracked_objects = defaultdict(dict)

        # try to Read next frame from the video if fail than break
        try:
            next(results)
            frame_counter += 1
        except Exception as e:
            print(e)
            break

        video_writer_ptr = None  # Initialize to None

        if frame_counter == 1:
            # get the height, and width, from the original frame
            height, width, _ = result.orig_img.shape

            # Initialize video_writer_ptr for anomaly_detection.mp4  width and height to be same as the video input
            fps = 30  # frame per second
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_anomaly_video_filename = 'anomaly_detection.mp4'  # Or your preferred name
            video_writer_ptr = cv2.VideoWriter(output_anomaly_video_filename, fourcc, fps, (width, height))


        # Detect objects
        bboxes, labels, confidences = detect_objects(result=result)

        # Track objects
        tracked_objects = track_objects(result=result,
                                        bboxes=bboxes,
                                        labels=labels,
                                        confidences=confidences,
                                        tracked_objects=tracked_objects,
                                        bbox_path=bbox_path,
                                        save_bbox_images=True)

        # detect anomaly
        tracked_objects = anomaly_detection(tracked_objects=tracked_objects,
                                            routine_map=routine_map,
                                            result=result,
                                            height=height,
                                            width=width,
                                            out=video_writer_ptr)

        # --------------------------------- Lab 3 ---------------------------------------------------------------------------

        # append the new tracked_objects data frame to the CSV file using values of tracked_objects.
        # Ensure columns match the header order.
        tracked_objects_df = pd.DataFrame(list(tracked_objects.values()))  # Convert values view to list for DataFrame
        # Ensure all header columns exist, adding missing ones with None
        for col in csv_header:
            if col not in tracked_objects_df.columns:
                tracked_objects_df[col] = None
        # Reorder columns to match the header and append
        tracked_objects_df = tracked_objects_df[csv_header]
        tracked_objects_df.to_csv(csv_filename, mode='a', header=False, index=False)
        # --------------------------------- Lab 3 ---------------------------------------------------------------------------

        # if pressed escape than break

    # Release video capture and writer
    if video_writer_ptr is not None:
        video_writer_ptr.release()
    # Close all windows

    pass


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
            #bbox_image_path equals empty string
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


#--------------------------------- Lab 2 -----------------------------------------
# define a function named hello_world
def hello_world():
    # (3)
    # print "hello world!"
    print("Hello World!")


# (4) go to the git repo and find the problem!!!

# (5)change the code such that you will get 100 in your grade!
#--------------------------------- Lab 2 -----------------------------------------


if __name__ == "__main__":
    tst = 1
    #---------------------------------  Lab 3 ------------------------------------------

    current_directory = os.getcwd()
    video_name_routine = os.path.join(current_directory, 'routine_frame.mp4')
    download_missing_video_files(video_name_routine=video_name_routine,
                                 video_link=params_links.routine_frame_link())
    run_main_routine_loop(video_name_routine, display=True)

    video_name_test = os.path.join(current_directory, 'test1.mp4')
    download_missing_video_files(video_name_routine=video_name_test,
                                 video_link=params_links.test1_link())
    run_main_anomaly_loop(video_name_test)
    #---------------------------------  Lab 3 ------------------------------------------

    #---------------------------------  Project  -----------------------------------------
    #
    # video_name_routine = os.path.join(current_directory, 'grass_routine.mp4')
    # download_missing_video_files(video_name_routine=video_name_routine,
    #                              video_link=params_links.grass_routine_link())
    # run_main_routine_loop(video_name_routine)
    # video_name_test = os.path.join(current_directory, 'grass_anomaly.mp4')
    # download_missing_video_files(video_name_routine=video_name_test,
    #                              video_link=params_links.grass_anomaly_link())
    # run_main_anomaly_loop(video_name_test)
    
    
    # video_name_routine = os.path.join(current_directory, 'concrete_routine.mp4')
    # download_missing_video_files(video_name_routine=video_name_routine,
    #                              video_link=params_links.concrete_routine_link())
    # run_main_routine_loop(video_name_routine)
    # video_name_test = os.path.join(current_directory, 'concrete_anomaly.mp4')
    # download_missing_video_files(video_name_routine=video_name_test,
    #                              video_link=params_links.concrete_anomaly_link())
    # run_main_anomaly_loop(video_name_test)
    
    
    
    # video_name_routine = os.path.join(current_directory, 'hall_routine.mp4')
    # download_missing_video_files(video_name_routine=video_name_routine,
    #                              video_link=params_links.hall_routine_link())
    # run_main_routine_loop(video_name_routine)
    # video_name_test = os.path.join(current_directory, 'hall_anomaly.mp4')
    # download_missing_video_files(video_name_routine=video_name_test,
    #                              video_link=params_links.hall_anomaly_link())
    # run_main_anomaly_loop(video_name_test)
    #---------------------------------  Project -----------------------------------------
