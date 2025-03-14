import pickle
import cv2
import gdown
# import matplotlib.pyplot as plt
# import matplotlib
# matplotlib.use('TkAgg')
import numpy as np
from main import run_main_anomaly_loop
from tagging import TaggingSystem
import pytest
import os
import params_links
import pandas

@pytest.mark.order(8)
@pytest.mark.parametrize("input_video_name, input_video_link, gt_csv_file_name, gt_csv_file_name_link, csv_output_file_name,"
                         " max_error, csv_input_file_name",
                         [('test1.mp4',
                           params_links.test1_link(),
                          'tagged_gt.csv',
                          params_links.csv_anomaly_link(),
                          'tagged.csv',
                           100,
                           "tracked_objects.csv")
                          ])
def test_check_created_csv_tag(input_video_name, input_video_link, gt_csv_file_name,
                                    gt_csv_file_name_link,  csv_output_file_name, max_error, csv_input_file_name):
    current_directory = os.getcwd()
    input_video_name = os.path.join(current_directory, input_video_name)
    if not os.path.exists(input_video_name):
        gdown.download(input_video_link, input_video_name)
    if not os.path.exists(gt_csv_file_name):
        gdown.download(gt_csv_file_name_link, gt_csv_file_name)
    anomaly_video_file = os.path.join(current_directory, 'anomaly_detection.mp4')
    # run_main_anomaly_loop(input_video_name) # no need to run this if test_object_detection_csv_creation was run

    #------------------------------un comment this part if you want to run and test---------------------
    # TaggingSystem(csv_input_file_name, 'background.png', 'routine_map.pkl')
    # cv2.destroyAllWindows()
    #------------------------------un comment this part if you want to run and test---------------------

    dataframe_gt = pandas.read_csv(gt_csv_file_name)
    dataframe = pandas.read_csv(csv_input_file_name)

    # check if number of columns are the same if so check if the title names match

    # Define the column you want to check 'tag'

    # Assert if the specific column is equal
    # Compare lists element-wise and track indices

    # assert false if different objects and print their values and indices


    pass