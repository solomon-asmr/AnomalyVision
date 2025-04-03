import pickle
import pandas as pd
from datetime import datetime
from collections import defaultdict
import copy
import datetime
import time
import numpy as np
import cv2
# from matplotlib import pyplot as plt
# import matplotlib
# matplotlib.use('TkAgg')
from pathlib import Path
from ultralytics import YOLO
import os
import gdown
import params_links


# --------------------------------- Lab 4 ---------------------------------------------------------------------------
def build_detections_and_routine_map(tracked_objects=None, routine_map=None, width=None, height=None):

    detection_frame = [[0,0],[0,0]]  # please !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line! such that the detection frame is zeros array size as the original frame

    # go over all the tracked objects and:

        # extract the x_upper_left, y_upper_left, x_lower_right, y_lower_right from the tracked_objects dictionary bbox key

        # calculate w and h

        # set the current detection as np.ones by the size w,h

        # create the detection frame by adding the detection at location x,y

        # create the routine map frame by adding the detection at location x,y

    return routine_map, detection_frame

# --------------------------------- Lab 4 ---------------------------------------------------------------------------

# ---------------------------------------------------------lab3---------------------------------------------------

def run_main_routine_loop(video_path=None):
    # initialize the csv_filename, results, bbox_path, fame_counter variables
    csv_filename, results, bbox_path, fame_counter = init_system(video_path)

    for result in results:
        # Initialize dictionary to store tracked objects
        tracked_objects = {}

        # try to Read next frame from the video if fail than break
        try:
            next(results)
            fame_counter += 1
        except Exception as e:
            print(e)
            break

        # if first frame then
        if fame_counter == 1:
            # get the width and height from the shape of result.orig_img
            height, width, channels = [0, 0, 0]


            # save the first frame from result.orig_img as 'background.png'  using cv2.imwwrite
            cv2.imwrite('background.png', np.zeros((height, width, channels), np.uint8)) #!!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!!

            # Initialize routine routine_map as a frame of ones as size of the result.orig_img
            routine_map = np.ones((0, 0, 0), dtype=np.float32)  #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            # ---------------------------------------------------------lab3---------------------------------------------------
            
            # --------------------------------- Lab 4 ---------------------------------------------------------------------------

            # Initialize output video writer for anomaly_detection.mp4  width and height to be same as the video input

        # Detect objects
        bboxes, labels, confidences = detect_objects(result)

        # Track objects
        tracked_objects = track_objects(result, bboxes, labels, confidences, tracked_objects, bbox_path)


        # build routine map
        routine_map, detection_frame = build_detections_and_routine_map(tracked_objects, routine_map, width, height)

        # show results (original frame, detection fame, noamalized routine_map as colormap_jet  # keep in comment for github

        # save detection frame to the output video

        # is pressed escape than break
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Save routine_map.pkl
    with open('routine_map.pkl', 'wb') as f:
        pickle.dump(routine_map, f)


    # release the output video

    # Close all windows

    # --------------------------------- Lab 4 ---------------------------------------------------------------------------

pass




#------------------------------------------------------- Lab 5 -----------------------------------------------------

def anomaly_detection(tracked_objects=None, routine_map=None, result=None, height=None, width=None, out=None):
    # Create probability map (normalized routine map by dividing each pixel by its maximum global value)

    # initialize the current_frame_detections as a zeros frame
    _, detection_frame = build_detections_and_routine_map(tracked_objects, routine_map, width, height)

    # create prediction_map as a multiplication between normalized motion frame and probability map

    # set pixel to 1 if prediction_map is equal to zero

    # create log_likelihood_map by the following formula 10*logarithm(prediction map)

    # perform noise removal by morphological filters kernel_size_open = (3, 3) kernel_size_close = (10, 10)

    # go over all the tracked objects keys and for each key perform the following:
    for track_object_index in tracked_objects.keys():

        # extract bounding box data

        # calculate score as the mean score inside the bounding box

        # add the score to the tracked objects
        tracked_objects[track_object_index]['score'] = track_object_index/10000 # !!!!!!!!!!!fix this !!!!!!!!!!!!

    # perform threshold on the log_likelihood_map (smaller than 2) equal to zero

    # create output frame by setting each pixel larger than zero to 255 and as uint8

    # write output video frame

    # show results  # keep in comment for github
    # cv2.imshow('Frame', result.plot())
    # cv2.imshow('anomaly frame', output_frame)

    return tracked_objects


def run_main_anomaly_loop(video_name_routine=None):
    csv_filename, results, bbox_path, frame_counter = init_system(video_name_routine)

    routine_map = 0 # !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line!!!! Read routine_map from routine_map.pkl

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

        if frame_counter == 1:


            # get the height, and width, from the original frame
            height = 0
            width = 0

            # Initialize video_writer_ptr for anomaly_detection.mp4  width and height to be same as the video input
            fps = 30 # frame per second
            video_writer_ptr = 0 # !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line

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

        # append the new tracked_objects data frame to the CSV file using values of tracked_objects. no need to save header and index
        tracked_objects_df = pd.DataFrame(tracked_objects.values())
        tracked_objects_df.to_csv(csv_filename, mode='a', header=False, index=False)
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

    bboxes = []  # please !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line to Extract bounding box coordinates (x,y,x,y) as a list of integers from results
    # extract labels, and confidences
    labels = [] # please !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line labels are the cls field inside boxes
    confidences = [] # please !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line confidence is the conf field
    return bboxes, labels, confidences


def track_objects(result=None, bboxes=None, labels=None, confidences=None, tracked_objects=None, bbox_path=None,
                  save_bbox_images=False):
    # extract the current_ids from the result,boxes.id only if its not None else currnet_id = -1

    # go over all the bboxes and:
        # extract x_upper_left, y_upper_left, x_lower_right, y_lower_right from the bounding box as numpy to list

        # Extract tracked object information (track_id, object_name, time_date, confidence)

        # crop the bounding box from the frame

        # resize the bounding box to 72X72 pixels

        # if save_bbox_images is True
            # bounding box image name is the track_id_time_date.jpg

            # Save bounding box image to the bbox_path
        # else
            #bbox_image_path equals empty string

        # Add tracked track_id, object_name, time_date, bbox_image_path confidence to a tracked_objects dictionary with the track_id as its key


    return tracked_objects


def init_system(video_path=None):
    # Initialize YOLOv8 model - name it "model" put in the weights of yolov8n.pt
    # set the results to be the model.track of the video_path with setting stream param to true
    results = iter([0,0])# !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line

    # set path for the bounding box images as ./bbox_images
    bbox_path = './bbox_images'
    # if bbox_path doesn't exists (using os.path.exists) then create bbox_path using os.path makeing dir


    ######################## tracker + detector + recognizer #############################
    csv_filename = 'tracked_objects.csv'  # !!!!!!!!!!!!!!!!fix this!!!!!!!!!!!!!!! line csv file name is tracked_objects.csv

    # if csv file exists then delete it (use os.path.exists and os.remove)


    # create a list of csv_header with the following  'bbox', 'track_id', 'object_name', 'time_date',
    # 'bbox_image_path', 'confidence', 'score'

    # Create a csv using pandas dataframe to_csv function, set the column names to be the csv_header list index False

    # set the frame_counter to zero
    fame_counter = 0

    return csv_filename, results, bbox_path, fame_counter


# ---------------------------------------------------------lab3---------------------------------------------------


#--------------------------------- Lab 2 -----------------------------------------
# define a function named hello_world
# (3)
# print "hello world!"
def hello_world():
    print("hello world!")
# (4) go to the git repo and find the problem!!!

# (5)change the code such that you will get 100 in your grade!

def hello_world():
    print('hello world!')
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

