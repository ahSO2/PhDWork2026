'''Each background method should intake:
BandA and B image pair (float datatype).
Flank mask.

And output:
Estimated background images (band A and B)
'''
import numpy as np
import matplotlib.pyplot as plt

def KA_C(bandA, bandB, flank_mask):
    return np.ones_like(bandA), np.ones_like(bandB)

def return_image_TEST_FN(bandA, bandB, flank_mask):
    return bandA, bandB

bg_method_names = {"KA_C": KA_C}
################# Post-AA-calc Corrections #################

def zero_flank(AA, IL, flank_mask):
    '''Subtract the mean value over the flank region from the whole image.'''
    relevant_pixels = np.ma.masked_where((flank_mask==1) & (AA.mask==False), AA)
    relevant_pixels = relevant_pixels.compressed()
    mean_value = np.ma.sum(relevant_pixels)/relevant_pixels.shape[0]
    return AA - mean_value

def zero_ICA(AA, IL, flank_mask):
    '''Extract the absorbance values on the ICA line.
    Shift the whole AA image so that the lowest value on this line is zero.'''
    mask = np.where(IL <= 0, 1, 0)
    mask = np.where(flank_mask == 0, 1, mask)
    ICA_vals = np.ma.masked_where(mask, AA)
    min_val = np.min(ICA_vals.compressed())
    return AA - min_val

correction_names = {"zero_ICA": zero_ICA}
