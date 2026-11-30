import cv2
import matplotlib.pyplot as plt
import numpy as np
import numpy.random
import pandas as pd
import sys

from EvaluationFunctions import *
from ReadingFunctions import *
from RefAreaSelectionFunctions import *
from Show import *

sys.path.append("C:/Users/ggp24ash/PycharmProjects/PhDWork2026/")
import VolcDictionaryWithCorrectClears

locations = ["Cotopaxi", "Kilauea", "Lascar", "Merapi", "Reventador"]
#locations = ["Merapi"]
filter_for_quality = "Good"
set_to_consider = "UnseenTest"
mod = 10
timesteps = ["image_name", "next_tensec_name", "prev_tensec_name"]
save_results = False
save_path = "C:/Users/ggp24ash/Documents/Scratch Data/BackgroundRefAreaSelection/CVFolds/Custom/"
rng = numpy.random.default_rng(42) #Create a random number generator with seed
paths_dictionary = {"df_path":"C:/Users/ggp24ash/PycharmProjects/PhDWork2026/Dataset/DatasetSplits/UpdatedTVTSplits/CrossValidationSplits/",
                    "data_path":"C:/Users/ggp24ash/Documents/Main Datasets/PlumeSegmentation/AllData_UpdatedCorrections2026/",
                    "data_path_temporal":"C:/Users/ggp24ash/Documents/Main Datasets/PlumeSegmentation/AllData_UpdatedCorrections2026_Temporal/",
                    "segmentation_masks_path":"C:/Users/ggp24ash/Documents/Main Datasets/PlumeSegmentation/ProcessedLabels_UpdatedAfterReview/",
                    "sensor_mark_masks_path":"C:/Users/ggp24ash/Documents/Main Datasets/SensorMarkMasks/",
                    "flank_masks_path":"C:/Users/ggp24ash/Documents/Main Datasets/PlumeSegmentation/FlankMasks/"}

##################### Script
columns = ["image_name", "volcano_name", "PP", "PN", "RP", "RN", "IOU", "F1", "PR"] #Metrics to save per image
summary_columns = ["fold", "PP", "PP_L", "PP_U", "PN", "PN_L", "PN_U", "RP", "RP_L", "RP_U", "RN", "RN_L", "RN_U", "IOU", "IOU_L", "IOU_U", "F1_M", "F1_L", "F1_U", "PR", "PR_L", "PR_U"]
overall_CV_fold_results_df = pd.DataFrame(columns=summary_columns) #Dataframe to store summary results for each fold
all_samples_metrics = pd.DataFrame(columns=columns)
for llo in locations: #Leaving out one location at a time

    metrics_df = pd.DataFrame(columns=columns)

    print("Running tests on " + llo + "-left-out CV Fold.")
    samples_df = pd.read_excel(paths_dictionary["df_path"] + llo + "_" + set_to_consider + ".xlsx")

    if filter_for_quality == "Good":
        samples_df = samples_df[samples_df["overall_obs"] == "No"]
        print("Selected " + str(samples_df.shape[0]) + " good quality samples.")
        samples_df.reset_index(inplace=True)
    elif filter_for_quality == "Low":
        samples_df = samples_df[samples_df["overall_obs"] == "Yes"]
        print("Selected " + str(samples_df.shape[0]) + " low quality samples.")
        samples_df.reset_index(inplace=True)

    print("Reading Samples:")
    for sample_index in range(0, samples_df.shape[0], mod):
        print(sample_index)
        # Read the timestep sequence
        print(samples_df["volcano_dictionary_name"][sample_index])
        volc_dictionary = VolcDictionaryWithCorrectClears.map_dictionary_name_to_dictionary(samples_df["volcano_dictionary_name"][sample_index])
        sequence, names, plume_mask, flank_mask = read_sample(sample_index, samples_df, timesteps, "A", volc_dictionary, paths_dictionary)
        sequence_B, names_B, NA, flank_mask = read_sample(sample_index, samples_df, timesteps, "B", volc_dictionary, paths_dictionary)

        #Blur my drawn flank masks slightly to ensure all flank pixels are excluded
        smoothed_flank_mask = cv2.blur(flank_mask * 5, (20, 20))
        flank_mask = np.where(smoothed_flank_mask < 5, 0, 1)

        bandB_zero = np.where(sequence_B[0] == 0, 5, 0)
        edge_mask = cv2.blur(bandB_zero, (11, 11))
        edge_mask[:, 0:6] = 1
        edge_mask[:, -5:] = 1
        edge_mask[0:6, :] = 1
        edge_mask[-5:, :] = 1
        to_mask = np.where(flank_mask == 0, 1, 0) + edge_mask

        #show_target_mask(sequence[0], plume_mask, edge_mask)
        inv_plume_mask = np.where(plume_mask == 0, 1, 0)
        ground_truth_bg = np.where(to_mask == 0, inv_plume_mask, 0)

        '''Idea: Combine indicators of background sky.'''

        brightness_percentile = np.percentile(np.ma.masked_where(to_mask, sequence[0]).compressed(), 90)
        high_brightness = np.where(sequence[0] > brightness_percentile, 1, 0)
        show(high_brightness)

        absorbance, method_name = relative_absorbance(sequence[0], sequence_B[0], flank_mask)
        absorbance = np.ma.masked_where(to_mask > 0, absorbance)
        low_absorbance = np.where(absorbance < np.percentile(absorbance.compressed(), 10), 1, 0)




        fig, axs = plt.subplots(ncols=2)
        axs[0].imshow(absorbance, cmap="gray")
        axs[1].imshow(low_absorbance, cmap="gray")
        plt.show()












