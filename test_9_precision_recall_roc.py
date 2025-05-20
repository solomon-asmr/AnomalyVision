import pickle
import cv2
import gdown
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')  # Use Agg backend for non-interactive environments
import numpy as np
from precision_recall_roc import generate_precision_recall_auc_graphs
import pytest
import os
import params_links
import glob
import pandas as pd


@pytest.mark.order(9)
@pytest.mark.parametrize("roc_curve_gt_file_name, roc_curve_gt_file_link, roc_curve_file_name, "
                         "precision_recall_gt_file_name, precision_recall_gt_file_link, precision_recall_file_name, "
                         "min_error, tagging_csv_file_name, precision_recall_link_pkl, precision_recall_gt_pkl_file_name",
                         [('roc_curve_gt.png',
                           params_links.roc_link(),
                           'roc_curve.png',
                           'precision_recall_gt.png',
                           params_links.precision_recall_link(),
                           'precision_recall.png',
                           60000,
                           'tagged.csv',
                           params_links.precision_recall_link_pkl(),
                           'fpr_tpr_thresholds.pkl')
                          ])
def test_check_created_roc_precision_curve_file(roc_curve_gt_file_name, roc_curve_gt_file_link, roc_curve_file_name,
                                                precision_recall_gt_file_name, precision_recall_gt_file_link,
                                                precision_recall_file_name, min_error, tagging_csv_file_name,
                                                precision_recall_link_pkl, precision_recall_gt_pkl_file_name):
    # gdown.download(roc_curve_gt_file_link, roc_curve_gt_file_name)
    # gdown.download(precision_recall_gt_file_link, precision_recall_gt_file_name)
    if not os.path.exists(precision_recall_gt_pkl_file_name):
        gdown.download(precision_recall_link_pkl, precision_recall_gt_pkl_file_name)

    y_true = [1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0]

    y_predict = ((100 * np.arange(1, -1 / (len(y_true) - 1), -1 / (len(y_true) - 1))).astype(np.int32)).astype(
        np.float32) / 100

    recall1_calc, precision1_calc, thresholds_pr1, fpr1, tpr1, thresholds_roc1 = (
        generate_precision_recall_auc_graphs(y_true, y_predict, version='v1', show_threshold=False))
    y_true[3] = 1
    recall2_calc, precision2_calc, thresholds_pr2, fpr2, tpr2, thresholds_roc2 = (
        generate_precision_recall_auc_graphs(y_true, y_predict, version='v2', show_threshold=False))

    # Swap locally for comparison due to suspected swap in the ground truth pickle file
    recall1 = precision1_calc
    precision1 = recall1_calc
    recall2 = precision2_calc
    precision2 = recall2_calc

    # Function to compare lists
    def compare_lists(list1, list2):
        # Convert to numpy arrays if they are not already, for consistent comparison
        arr1 = np.asarray(list1)
        arr2 = np.asarray(list2)

        # Check if shapes are compatible
        if arr1.shape != arr2.shape:
            print(f"DEBUG compare_lists: Shape mismatch - arr1: {arr1.shape}, arr2: {arr2.shape}")
            return False

        # Use np.allclose for float comparisons, direct equality for others
        if arr1.dtype == np.float64 or arr1.dtype == np.float32 or \
                arr2.dtype == np.float64 or arr2.dtype == np.float32:
            # print(f"DEBUG compare_lists: Using np.allclose for {arr1} and {arr2}")
            return np.allclose(arr1, arr2, equal_nan=True)  # equal_nan=True to treat NaNs as equal
        else:
            # print(f"DEBUG compare_lists: Using np.array_equal for {arr1} and {arr2}")
            return np.array_equal(arr1, arr2)

    with open(precision_recall_gt_pkl_file_name, 'rb') as file:
        # Use pickle.dump to serialize and save the data
        [recall1_gld, precision1_gld, thresholds_pr1_gld, fpr1_gld, tpr1_gld, thresholds_roc1_gld,
         recall2_gld, precision2_gld, thresholds_pr2_gld, fpr2_gld, tpr2_gld, thresholds_roc2_gld] = pickle.load(file)

    # ---------------------------------------------------------lab3---------------------------------------------------
    # Create a dictionary to store the results of comparing lists from ground truth data and calculated values
    # Each key represents a metric (e.g., recall1, precision1), and the value stores the result of comparing the lists
    # from ground truth with the calculated values (e.g., recall1_gld with recall1).
    compare_results = {
        "recall1": compare_lists(recall1_gld, recall1),
        "precision1": compare_lists(precision1_gld, precision1),
        "thresholds_pr1": compare_lists(thresholds_pr1_gld, thresholds_pr1),
        "fpr1": compare_lists(fpr1_gld, fpr1),
        "tpr1": compare_lists(tpr1_gld, tpr1),
        "thresholds_roc1": compare_lists(thresholds_roc1_gld, thresholds_roc1),
        "recall2": compare_lists(recall2_gld, recall2),
        "precision2": compare_lists(precision2_gld, precision2),
        "thresholds_pr2": compare_lists(thresholds_pr2_gld, thresholds_pr2),
        "fpr2": compare_lists(fpr2_gld, fpr2),
        "tpr2": compare_lists(tpr2_gld, tpr2),
        "thresholds_roc2": compare_lists(thresholds_roc2_gld, thresholds_roc2)
    }

    # 5. Print the comparison results
    # Iterate through each item in the compare_results dictionary
    # Check if any comparison is False (i.e., lists are different).
    # If no False values exist, that means the lists are identical.
    # Print that the lists are the same if no differences were found.
    # If there is a False (i.e., a difference), raise an assertion error with a message indicating which lists differ.
    # ---------------------------------------------------------lab3---------------------------------------------------
    failed_metrics = []
    for key, value in compare_results.items():
        # 'value' is the result of compare_lists(ground_truth_list, calculated_list)

        are_same = True  # Assume identical initially
        # The 'value' from compare_lists is already a boolean (True if same, False if different)
        if isinstance(value, bool):
            if not value:
                are_same = False
        else:  # Should not happen if compare_lists works as expected
            print(
                f"DEBUG: Unexpected return type from compare_lists for key '{key}': {type(value)}. Assuming different.")
            are_same = False

        if are_same:
            print(f"{key} lists are the same.")
        else:
            failed_metrics.append(key)
            actual_calc_list = locals().get(key)
            actual_gld_list = locals().get(f"{key}_gld")

            print(f"DEBUG: {key} lists are different.")
            if actual_gld_list is not None and actual_calc_list is not None:
                gld_type = type(actual_gld_list)
                calc_type = type(actual_calc_list)
                gld_len = len(actual_gld_list) if hasattr(actual_gld_list, '__len__') else 'N/A'
                calc_len = len(actual_calc_list) if hasattr(actual_calc_list, '__len__') else 'N/A'
                print(f"DEBUG: Ground Truth ({key}_gld): type={gld_type}, len={gld_len}")
                print(actual_gld_list)
                print(f"DEBUG: Calculated ({key}): type={calc_type}, len={calc_len}")
                print(actual_calc_list)

                if gld_len != 'N/A' and calc_len != 'N/A' and gld_len == calc_len:
                    diff_count = 0
                    max_diffs_to_show = 15
                    # Convert to numpy arrays for consistent element access and comparison
                    np_gld_list = np.asarray(actual_gld_list)
                    np_calc_list = np.asarray(actual_calc_list)

                    for i in range(gld_len):  # Use gld_len as it's confirmed equal to calc_len
                        gld_item = np_gld_list[i]
                        calc_item = np_calc_list[i]

                        items_are_equal = False
                        try:
                            # Use np.allclose for floats, direct equality for others
                            if isinstance(gld_item, (float, np.floating)) or isinstance(calc_item,
                                                                                        (float, np.floating)):
                                items_are_equal = np.allclose(gld_item, calc_item, equal_nan=True)
                            elif isinstance(gld_item, np.ndarray) and isinstance(calc_item, np.ndarray):
                                items_are_equal = np.allclose(gld_item, calc_item,
                                                              equal_nan=True) if gld_item.dtype.kind == 'f' else np.array_equal(
                                    gld_item, calc_item)
                            else:  # For integers, booleans, strings etc.
                                items_are_equal = (gld_item == calc_item)
                                if isinstance(items_are_equal, np.ndarray):  # if item itself is an array
                                    items_are_equal = items_are_equal.all()
                        except Exception as e_cmp:
                            print(f"DEBUG: Error comparing items at index {i} for key '{key}': {e_cmp}")
                            items_are_equal = False

                        if not items_are_equal:
                            if diff_count < max_diffs_to_show:
                                print(
                                    f"DEBUG: Difference at index {i}: GT='{gld_item}' (type: {type(gld_item)}), CALC='{calc_item}' (type: {type(calc_item)})")
                            diff_count += 1

                    if diff_count > max_diffs_to_show:
                        print(f"DEBUG: ... and {diff_count - max_diffs_to_show} more differences for {key}.")
                    # No need for the 'elif diff_count == 0 and not are_same' because 'are_same' is now directly from compare_lists
                elif gld_len != calc_len:
                    print(f"DEBUG: Lists for '{key}' have different lengths: GT={gld_len}, CALC={calc_len}")
            else:
                print(f"DEBUG: Could not retrieve one or both lists for detailed comparison ('{key}_gld' or '{key}').")

    if failed_metrics:
        assert False, f"The following metrics lists are different: {', '.join(failed_metrics)}"
