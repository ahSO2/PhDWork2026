import copy

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, auc
from ScalingFunctions import min_max_scale
from Show import show


def calculate_conf_counts(predicted_mask, true_mask, exclude):
    '''The positive (clear-sky) pixels in each mask should be indicated by 1s.
    Ommit any pixels covered by 1s in the "exclude" mask from the counts.'''

    true_p_mask = np.where(true_mask == 1, predicted_mask, 0)
    true_p_mask = np.where(exclude == 1, 0, true_p_mask)
    TP = np.sum(true_p_mask)

    predicted_negative = np.where(predicted_mask == 0, 1, 0)
    true_n_mask = np.where(true_mask == 0, predicted_negative, 0)
    true_n_mask = np.where(exclude == 1, 0, true_n_mask)
    TN = np.sum(true_n_mask)

    false_p_mask = np.where(true_mask == 0, predicted_mask, 0)
    false_p_mask = np.where(exclude == 1, 0, false_p_mask)
    FP = np.sum(false_p_mask)

    false_n_mask = np.where(predicted_mask == 0, true_mask, 0)
    false_n_mask = np.where(exclude == 1, 0, false_n_mask)
    FN = np.sum(false_n_mask)

    #total = true_n_mask + 2*false_n_mask + 3*false_p_mask + 4*true_p_mask
    #show(total)

    return TP, TN, FP, FN

def per_class_precision(TP, TN, FP, FN):
    '''Calculating the precision of positive and negative predictions,
    giving a value of 1 if there are no predictions of that class.'''

    #Precision of prediction of the positive class
    if TP + FP == 0:
        PP = 1
    else:
        PP = TP/(TP + FP)

    #Precision of the negative class
    if TN + FN == 0:
        PN = 1
    else:
        PN = TN/(TN + FN)
    return PP, PN

def per_class_recall(TP, TN, FP, FN):
    '''Calculate the recall of truly positive and negative pixels,
    returning np.nan if there are no pixels of that class.'''

    #Recall of truly positive samples
    if TP + FN == 0:
        RP = np.nan #There are no positive samples to recall
    else:
        RP = TP/(TP + FN)

    #Recall of truly negative samples
    if TN + FP == 0:
        RN = np.nan #There are no negative samples to recall
    else:
        RN = TN/(TN + FP)
    return RP, RN

def intersection_over_union(TP, TN, FP, FN):
    '''Calculate the IOU, returning 1-(FP/total_pixels) if the true mask is exactly zero.'''
    if TP + FN == 0: #If the ground truth mask is zeroes, take the proportion of the negative class which is false-positive
        IOU = 1 - (FP/(FP + TN))
    else:
        IOU = TP/(TP + FP + FN)
    return IOU

def F1_score(P, R):
    if P + R == 0:
        F1 = 0
    else:
        F1 = (2 * P * R)/(P + R)

    return F1

def mean_with_95p_bootstrap(array, rng):
    '''Intakes and passes back a random number generator object (which can be initialised
    outwith this function with a seed). '''
    mean = np.nanmean(array)

    bootstrap_means = []

    # Bootstrap CI
    for b in range(0, 1000):
        selection = rng.choice(array, array.shape[0], replace=True)
        bootstrap_means.append(np.nanmean(selection))

    lower = np.percentile(bootstrap_means, q=2.5)
    upper = np.percentile(bootstrap_means, q=97.5)
    return np.round(mean, 4), np.round(lower, 4), np.round(upper, 4), rng

def location_balanced_mean(array, locations):

    values_df = pd.DataFrame()
    values_df["value"] = array
    values_df["location"] = locations

    location_means = []
    for location in set(locations):
        location_samples = values_df[values_df["location"] == location]
        location_means.append(np.nanmean(location_samples["value"]))
    return np.nanmean(location_means)


def location_balanced_mean_with_95p_bootstrap(values, locations, rng):

    balanced_mean = location_balanced_mean(values, locations)

    bootstrap_balanced_means = []

    values_df = pd.DataFrame()
    values_df["value"] = values
    values_df["location"] = locations

    # Bootstrap CI
    for b in range(0, 1000):
        sample = values_df.sample(n=values_df.shape[0], replace=True, random_state=rng)
        bootstrap_balanced_means.append(location_balanced_mean(sample["value"], sample["location"]))
    lower = np.percentile(bootstrap_balanced_means, q=2.5)
    upper = np.percentile(bootstrap_balanced_means, q=97.5)

    return np.round(balanced_mean, 4), np.round(lower, 4), np.round(upper, 4), rng


def variance_ratio(bandA, bandB, selected_ref_area, manual_ref_area, flank_mask):
    '''Calculate the rough absorbance, then take the ratio of its standard deviation in the selected
    reference area over the ground truth reference area.'''

    #Mask out where bandB = 0
    inv_flank_mask = np.where(flank_mask == 0, 1, 0)
    bandB_zero_mask = np.where(bandB == 0, 5, 0)
    edge_mask = cv2.blur(bandB_zero_mask, (5, 5))
    edge_mask[:, 0:6] = 1
    edge_mask[:, -5:] = 1
    edge_mask[0:6, :] = 1
    edge_mask[-5:, :] = 1
    edge_mask = edge_mask + inv_flank_mask

    bandA_copy = copy.deepcopy(bandA)
    bandA_copy = np.ma.masked_where(edge_mask>0, bandA_copy)

    # Then calculate the absorbance (without accounting for backgrounds)
    ratio = np.ma.divide(bandA_copy.astype(np.float32), bandB.astype(np.float32))
    ratio = -1 * np.ma.log(ratio)

    selected_values = np.ma.masked_where(selected_ref_area == 0, ratio)
    selected_values.mask = np.where(edge_mask > 0, 1, selected_values.mask)
    selected_values = selected_values.compressed()

    gt_values = np.ma.masked_where(manual_ref_area == 0, ratio)
    gt_values.mask = np.where(edge_mask > 0, 1, gt_values.mask)
    gt_values = gt_values.compressed()

    if selected_values.shape[0] > 0:
        selected_sd = np.std(selected_values)
    else:
        selected_sd = 0
    if gt_values.shape[0] > 0:
        gt_sd = np.std(gt_values)
    else:
        gt_sd = 0

    if gt_sd == 0: #If the ground truth reference area is constant or doesn't have any area
        return 1
    else:
        return min(selected_sd/gt_sd, 1) #Return the proportion of the standard deviation that is represented (1 if the ref area gives an accurate or an overestimation of the background veriability)

def percentile_ratio(bandA, bandB, selected_ref_area, manual_ref_area, flank_mask):
    '''Calculate the rough absorbance. For both the selected background values (excluding gt plume mask), and the
    manually defined values, calculate the range between the 97.5th percentile and 2.5th percentile values.
    Return the ratio of these values.'''

    #Mask out where bandB = 0
    inv_flank_mask = np.where(flank_mask == 0, 1, 0)
    bandB_zero_mask = np.where(bandB == 0, 5, 0)
    edge_mask = cv2.blur(bandB_zero_mask, (5, 5))
    edge_mask[:, 0:6] = 1
    edge_mask[:, -5:] = 1
    edge_mask[0:6, :] = 1
    edge_mask[-5:, :] = 1
    edge_mask = edge_mask + inv_flank_mask

    bandA_copy = copy.deepcopy(bandA)
    bandA_copy = np.ma.masked_where(edge_mask>0, bandA_copy)

    # Then calculate the absorbance (without accounting for backgrounds)
    ratio = np.ma.divide(bandA_copy.astype(np.float32), bandB.astype(np.float32))
    ratio = -1 * np.ma.log(ratio)

    selected_values = np.ma.masked_where(selected_ref_area == 0, ratio)
    selected_values.mask = np.where(edge_mask > 0, 1, selected_values.mask)
    selected_values.mask = np.where(manual_ref_area == 0, 1, selected_values.mask)
    #show(selected_values)
    selected_values = selected_values.compressed()

    gt_values = np.ma.masked_where(manual_ref_area == 0, ratio)
    gt_values.mask = np.where(edge_mask > 0, 1, gt_values.mask)
    #show(gt_values)
    gt_values = gt_values.compressed()

    if selected_values.shape[0] > 0:
        p_u_selected = np.percentile(selected_values, 97.5)
        p_l_selected = np.percentile(selected_values, 2.5)
        selected_range = p_u_selected - p_l_selected
    else:
        selected_range = 0
    if gt_values.shape[0] > 0:
        p_u_gt = np.percentile(gt_values, 97.5)
        p_l_gt = np.percentile(gt_values, 2.5)
        gt_range = p_u_gt - p_l_gt
    else:
        gt_range = 0

    if gt_range == 0: #If the ground truth reference area is constant or doesn't have any area
        return np.nan
    else:
        return selected_range/gt_range #Return the proportion of the 95th percentile range of ground truth values which are represented by the selected pixels

def find_recall_at_precision_level(recalls, precisions, precision_level):
    '''Return the highest recall obtained when precision is greater than
    the given value.'''

    rel_indexes = [i for i in range(len(recalls)) if precisions[i] > precision_level]
    rel_recalls = [recalls[ri] for ri in rel_indexes]
    #print("Max recall at precision " + str(precision_level)  + " is " + str(max(rel_recalls)))
    return max(rel_recalls)

def find_precision_at_recall_level(recalls, precisions, recall_level):
    '''Return the highest precision obtained for thresholds at which recall
    is greater than the specified value.'''

    rel_indexes = [i for i in range(len(recalls)) if recalls[i] > recall_level]
    rel_precisions = [precisions[ri] for ri in rel_indexes]
    #print("Max precision at recall " + str(recall_level) + " is " + str(max(rel_precisions)))
    return max(rel_precisions)
def AUC_PR(predictions, ground_truth, flank_mask, exclude_edges, bandB, plot=False, min_true_pos = 1):
    '''Mask out any pixels which are already masked, plus any indicated with a
    0 in flank-mask, or 0 in bandB.'''

    #print(np.nansum(ground_truth))

    if np.nansum(ground_truth) < min_true_pos:
        #show(ground_truth)
        #If the true mask is zero, then set AUC and recall-at-precision values to undefined
        return np.nan, np.nan, np.nan, np.nan, np.nan

    else:
        p = copy.deepcopy(predictions)

        gt = copy.deepcopy(ground_truth)

        to_mask = np.where(flank_mask == 0, 1, 0)

        bandB_zero_mask = np.where(bandB == 0, 5, 0)
        edge_mask = cv2.blur(bandB_zero_mask, (11, 11))
        edge_mask[:, 0:6] = 1
        edge_mask[:, -5:] = 1
        edge_mask[0:6, :] = 1
        edge_mask[-5:, :] = 1
        to_mask += edge_mask

        if np.ma.isMaskedArray(p):
            to_mask += p.mask.astype(np.uint8)
        if np.ma.isMaskedArray(gt):
            to_mask += gt.mask.astype(np.uint8)

        p = np.ma.masked_where(to_mask > 0, p)
        gt = np.ma.masked_where(to_mask > 0, gt)

        if plot == True:
            fig, axs = plt.subplots(ncols=2)
            axs[0].imshow(p, cmap="gray")
            axs[1].imshow(gt, cmap="gray")
            plt.show()

        precisions, recalls, thresholds = precision_recall_curve(y_true=gt.compressed(), y_score=p.compressed())
        auc_val = auc(recalls, precisions)
        #print(auc_val)

        r_99 = find_recall_at_precision_level(recalls, precisions, precision_level=0.99)
        r_95 = find_recall_at_precision_level(recalls, precisions, precision_level=0.95)
        r_90 = find_recall_at_precision_level(recalls, precisions, precision_level=0.90)
        p_99 = find_precision_at_recall_level(recalls, precisions, recall_level=0.99)

        if plot==True:
            #cm = 1 / 2.54  # centimeters in inches
            #fig, ax = plt.subplots(figsize=(18 * cm, 18 * cm))
            #ax.plot(recalls, precisions)
            #ax.set_xlabel("Recall", fontsize=14)
            #ax.set_ylabel("Precision", fontsize=14)
            #plt.show()
            #precision_g99 = [i for i in range(0, len(precisions)) if precisions[i] >= 0.99]

            cm = 1 / 2.54  # centimeters in inches
            fig, ax = plt.subplots(figsize=(18 * cm, 18 * cm))
            ax.plot(thresholds, precisions[:-1], label="precision")
            ax.plot(thresholds, recalls[:-1], label="recall")
            #plt.axvline(x=thresholds[precision_g99[0]], c="red", linestyle="--")
            ax.set_xlabel("Threshold", fontsize=14)
            ax.set_ylabel("Precision/Recall", fontsize=14)
            plt.legend(fontsize=14)
            plt.show()

    return auc_val, r_99, r_95, r_90, p_99

def activation_ratio(predictions, plume_mask, flank_mask, bandB):
    '''Scale the activation function (indicating background) to range[0,1].
    Take the inverse.
    Take the ratio of the mean value in the plume vs. the background.'''

    bandB_zero_mask = np.where(bandB == 0, 5, 0)
    edge_mask = cv2.blur(bandB_zero_mask, (5, 5))
    edge_mask[:, 0:6] = 1
    edge_mask[:, -5:] = 1
    edge_mask[0:6, :] = 1
    edge_mask[-5:, :] = 1

    to_mask = edge_mask + np.where(flank_mask == 0, 1, 0)

    p_bg = np.ma.masked_where(to_mask, predictions)

    #Scale to [0, 1]
    p_bg = min_max_scale(p_bg)
    #Invert
    ac = np.ones_like(p_bg) - p_bg

    #Activations for plume pixels
    mask_out_sky = to_mask + np.where(plume_mask == 0, 1, 0)
    ac_pl = np.ma.masked_where(mask_out_sky > 0, ac)

    #Activations for sky pixels
    mask_out_plume = to_mask + plume_mask
    ac_sk = np.ma.masked_where(mask_out_plume > 0, ac)

    if 1 == 1:
        fig, axs = plt.subplots(ncols=2)
        axs[0].imshow(ac_pl, vmax=1, vmin=0)
        axs[1].imshow(ac_sk, vmax=1, vmin=0)
        plt.show()

    if np.ma.median(ac_sk) != 0:
        ac_ratio = np.ma.median(ac_pl)/np.ma.median(ac_sk)
    else:
        pass