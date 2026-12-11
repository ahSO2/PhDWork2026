'''Each background method should intake:
BandA and B image pair (float datatype).
Flank mask.

And output:
Estimated background images (band A and B)
'''
import copy
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pyplis
from sklearn.preprocessing import PolynomialFeatures
from sklearn import linear_model



def KA_C(bandA, bandB, flank_mask, volc_dict, plot=False):
    return np.ones_like(bandA), np.ones_like(bandB)

def DD_A(bandA, bandB, flank_mask, volc_dict, plot=False):
    '''Select the maximum pixel value in the band A image within a rectangular
    region at the top of the image. Select a small circular region around this
    point from which to take the average band A value. '''

    tl = volc_dict["DD_tl"]
    br = volc_dict["DD_br"]
    sky_region = bandA[tl[0]:br[0] + 1, tl[1]:br[1] + 1].copy()
    circle_radius = 20

    # Smooth the sky region so that noise doesn't affect the maximum
    sky_region = cv2.blur(sky_region, (5, 5))

    # Set any values which overlap with the area where band B is zero to the minimum value, so that they don't get selected as the reference value
    region_bandB = bandB[tl[0]:br[0] + 1, tl[1]:br[1] + 1].copy()
    sky_region = np.where(region_bandB == 0, np.min(sky_region), sky_region)

    max_flattened = np.argmax(sky_region)
    row_in_region = int(np.floor(max_flattened / sky_region.shape[1]))
    column_in_region = int(max_flattened % sky_region.shape[1])
    max_index = (tl[0] + row_in_region, tl[1] + column_in_region)  # Center in numpy coordinates

    circle_mask = cv2.circle(np.zeros_like(bandA), center=(max_index[1], max_index[0]), radius=circle_radius, color=1,
                             thickness=-1)
    #TODO Added: Exclude pixels where band B is zero from the mean value calculation
    circle_mask_in_rect = np.where(bandB == 0, 0, circle_mask)

    circle_pixel_vals = np.where(circle_mask_in_rect == 1, bandA, 0)
    circle_mean_value = np.sum(circle_pixel_vals) / np.sum(circle_mask_in_rect)

    circle_pixel_vals_B = np.where(circle_mask_in_rect == 1, bandB, 0)
    circle_mean_value_B = np.sum(circle_pixel_vals_B)/np.sum(circle_mask_in_rect)

    if plot == True:
        fig, axs = plt.subplots(ncols=2)
        bandA_copy = bandA.copy()
        img_to_show_A = cv2.rectangle(bandA_copy, (tl[1], tl[0]), (br[1], br[0]), color=int(np.min(bandA_copy)))
        img_to_show_A = np.where(circle_mask == 1, circle_mean_value, img_to_show_A)
        img_to_show_A = cv2.circle(img_to_show_A, center=(max_index[1], max_index[0]), radius=circle_radius,
                                 color=int(np.min(bandA)))
        axs[0].imshow(img_to_show_A, cmap="gray")
        bandB_copy = bandB.copy()
        img_to_show_B = cv2.rectangle(bandB_copy, (tl[1], tl[0]), (br[1], br[0]), color=int(np.min(bandB_copy)))
        img_to_show_B = np.where(circle_mask == 1, circle_mean_value_B, img_to_show_B)
        img_to_show_B = cv2.circle(img_to_show_B, center=(max_index[1], max_index[0]), radius=circle_radius,
                                   color=int(np.min(bandA)))
        axs[1].imshow(img_to_show_B, cmap="gray")
        plt.show()
    return np.ones_like(bandA) * circle_mean_value, np.ones_like(bandB) * circle_mean_value_B

def DD_R(bandA, bandB, flank_mask, volc_dict, plot=False):
    '''Select the minimum of -ln(bandA/bandB) value within a rectangular region at the top of the image. Select a small circular region around this
        point from which to take the average ratio value. Any overlap of the selected circle with the areas where bandB=0 is removed from the selected
        region. Then the average value is taken as the constant background estimate.'''

    # TODO Note: As standard I have used a rectangle with tl = (30,30), br = (130, 618).
    # But for each dictionary, if the rectangle is near to the zero-area in bandB (from registration)
    # then I move the corners so there is about 10pixels leeway on each edge.

    tl = volc_dict["DD_tl"]
    br = volc_dict["DD_br"]
    circle_radius = 20

    # First mask out the edges which cause artificial high absorbance values
    bandA_copy = bandA.copy()
    bandA_copy = np.ma.masked_where(bandB == 0, bandA_copy)

    # Then calculate the absorbance (without accounting for backgrounds)
    ratio = np.ma.divide(bandA_copy.astype(np.float32), bandB.astype(np.float32))
    ratio = -1 * np.ma.log(ratio)

    # Blur slightly to avoid small imperfections impacting the min value
    # Again mask out edges which are introduced by the blur
    ratio = cv2.blur(ratio, (5, 5))
    bandB_zero = np.where(bandB == 0, 5, 0)
    edge_mask = cv2.blur(bandB_zero, (11, 11))
    edge_mask[:, 0:6] = 1
    edge_mask[:, -5:] = 1
    edge_mask[0:6, :] = 1
    edge_mask[-5:, :] = 1
    ratio = np.ma.masked_where(edge_mask > 0, ratio)

    # Select the sky region, copying over the masked areas too
    sky_region = ratio[tl[0]:br[0] + 1, tl[1]:br[1] + 1]
    sky_region_mask = ratio.mask[tl[0]:br[0] + 1, tl[1]:br[1] + 1]
    sky_region = np.ma.masked_where(sky_region_mask, sky_region)

    # Find the minimum valued pixel
    min_flattened = np.ma.argmin(sky_region)
    row_in_region = int(np.floor(min_flattened / sky_region.shape[1]))
    column_in_region = int(min_flattened % sky_region.shape[1])
    min_index = (tl[0] + row_in_region, tl[1] + column_in_region)  # Center in numpy coordinates

    circle_mask = cv2.circle(np.zeros_like(bandA), center=(min_index[1], min_index[0]), radius=circle_radius, color=1, thickness=-1)
    circle_mask = np.where(ratio.mask, 0, circle_mask)
    circle_pixel_vals = np.where(circle_mask == 1, ratio, 0)
    circle_mean_value = np.sum(circle_pixel_vals) / np.sum(circle_mask)

    bandA_val = bandA[tl[0] + row_in_region, tl[1] + column_in_region]
    bandB_val = bandB[tl[0] + row_in_region, tl[1] + column_in_region]

    if plot == True:
        img_to_show = copy.deepcopy(ratio)
        img_to_show = cv2.rectangle(img_to_show, (tl[1], tl[0]), (br[1], br[0]), color=100)
        img_to_show = np.where(circle_mask == 1, circle_mean_value, img_to_show)
        img_to_show = cv2.circle(img_to_show, center=(min_index[1], min_index[0]), radius=circle_radius, color=100)
        img_to_show = np.ma.masked_where(ratio.mask, img_to_show)
        plt.imshow(img_to_show, cmap="YlGnBu_r", vmin=np.ma.min(ratio), vmax=np.ma.max(ratio))
        plt.colorbar()
        plt.show()

    return np.ones_like(bandA) * bandA_val, np.ones_like(bandB) * bandB_val

def GL_AM(bandA, bandB, flank_mask, volc_dict, plot=False):
    '''Determine background pixels by thresholding on bandA intensity (threshold based
       on the reference areas) and then exclusion of pixels which are moving (based on motion est alg).'''
    #TODO See note about timestep imgs below!!

    # Note the selection of certain rows of each image is because the calculations are done at pyramid level 4 (equiv to
    # division by 2^4=16), and so each dimension needs to be divisible by 16. The removed rows are added again at the end
    # to return the correct dimensions.

    bandA_obj_d = pyplis.image.Img(bandA[:-6, :-8]).to_pyrlevel(4)
    next_img_obj_d = pyplis.image.Img(bandA[:-6, :-8]).to_pyrlevel(4)

    #TODO Need to input timestep image rather than duplicate for mvmt thresh!!
    bg_pixels_d = pyplis.plumebackground.find_sky_background(bandA_obj_d, next_img_obj_d, bgmodel_settings_dict=None,
                                                           lower_thresh=None, apply_movement_search=True)
    band_B_zero_mask = np.where(bandB == 0, 100, 0).astype(np.uint8)
    band_B_zero_mask_d = pyplis.image.Img(band_B_zero_mask[:-6, :-8]).to_pyrlevel(4)
    bg_pixels_d_B = np.where(band_B_zero_mask_d.img > 0, 0, bg_pixels_d)

    #Mask out edges where bandB is zero from background mask before making bandB fit
    bg_model = pyplis.PlumeBackgroundModel()
    bandA_obj = pyplis.image.Img(bandA[:-6, :-8])
    bandB_obj = pyplis.image.Img(bandB[:-6, :-8])

    bandA_obj_d = bandA_obj.to_pyrlevel(4)
    bandB_obj_d = bandB_obj.to_pyrlevel(4)
    #mask_obj.to_pyrlevel(4)

    bg_est_A_d = bg_model.bg_from_poly_surface_fit(bandA_obj_d, mask=bg_pixels_d, pyrlevel=4)
    bg_est_B_d = bg_model.bg_from_poly_surface_fit(bandB_obj_d, mask=bg_pixels_d_B, pyrlevel=4)

    #Need to upsample back to the original size
    bg_est_A = pyplis.Img(bg_est_A_d).pyr_up(4)
    bg_est_B = pyplis.Img(bg_est_B_d).pyr_up(4)

    #Then add back the bottom two rows
    bg_est_A = np.concatenate([bg_est_A.img, np.tile(bg_est_A.img[-1:,:], (6,1))], axis=0)

    bg_est_A = np.concatenate([bg_est_A, np.tile(bg_est_A[:,-1:], (1,8))], axis=1)
    bg_est_B = np.concatenate([bg_est_B.img, np.tile(bg_est_B.img[-1:, :],(6,1))], axis=0)
    bg_est_B = np.concatenate([bg_est_B, np.tile(bg_est_B[:, -1:], (1,8))], axis=1)

    if plot == True:
        fig, axs = plt.subplots(ncols=3)
        axs[0].imshow(np.where(bg_pixels_d == 1, bandA_obj_d.img, np.min(bandA_obj_d.img)), cmap="gray", vmax=np.max(bandA_obj_d.img), vmin=np.min(bandA_obj_d.img))
        axs[1].imshow(bg_est_A_d, cmap="gray", vmax=np.max(bandA_obj_d.img), vmin=np.min(bandA_obj_d.img))
        axs[2].imshow(bg_est_A, cmap="gray", vmax=np.max(bandA_obj_d.img), vmin=np.min(bandA_obj_d.img))
        plt.show()
        fig, axs = plt.subplots(ncols=3)
        axs[0].imshow(np.where(bg_pixels_d_B == 1, bandB_obj_d.img, np.min(bandB_obj_d.img)), cmap="gray", vmax=np.max(bandB_obj_d.img),
                      vmin=np.min(bandB_obj_d.img))
        axs[1].imshow(bg_est_B_d, cmap="gray", vmax=np.max(bandB_obj_d.img), vmin=np.min(bandB_obj_d.img))
        axs[2].imshow(bg_est_B, cmap="gray", vmax=np.max(bandB_obj_d.img), vmin=np.min(bandB_obj_d.img))
        plt.show()

    return bg_est_A, bg_est_B


def polynomial_fit(masked_image, degree=2, plot=False):
    '''Fit a 2D polynomial to the unmasked pixels of the given image,
    and return the value of the fitted polynomial for every pixel.'''
    #An object which maps an array of x,y coords to [intercept, x, y, xy, x^2, y^2 ...] dependent on specified degree
    poly_features_map = PolynomialFeatures(degree=degree)

    #Create a (n_pixels x 2) array of the x and y coords of each unmasked point in the image
    x_range = np.arange(0, masked_image.shape[1])
    y_range = np.arange(0, masked_image.shape[0])
    X, Y = np.meshgrid(x_range, y_range)

    masked_X = np.ma.masked_where(masked_image.mask, X)
    masked_Y = np.ma.masked_where(masked_image.mask, Y)
    unmasked_coords = np.stack([masked_X.compressed(), masked_Y.compressed()], axis=1)
    #Transform the coordinates of the unmasked points to the polynomial multiples required to input into the linear fit
    polynomial_inputs = poly_features_map.fit_transform(unmasked_coords)

    #Create an array holding coordinates of all points in the image, and map to the required polynomial imput values
    all_img_coords = np.stack([X.flatten(), Y.flatten()], axis=-1)
    all_img_coords_polynomial = poly_features_map.fit_transform(all_img_coords)

    regression_model = linear_model.LinearRegression()

    regression_model.fit(polynomial_inputs, masked_image.compressed())

    fitted_image = regression_model.predict(all_img_coords_polynomial)

    #Now map back to the original image dimension
    fitted_image = fitted_image.reshape((masked_image.shape[0], masked_image.shape[1]))

    if plot == True:
        fig, axs = plt.subplots(ncols=2)
        left = axs[0].imshow(masked_image, cmap="gray")
        axs[0].set_title("Original")
        right = axs[1].imshow(fitted_image, cmap="gray", vmin=np.ma.min(masked_image), vmax=np.ma.max(masked_image))
        axs[1].set_title("Fitted Estimate")
        fig.colorbar(right, ax=axs[0:2], location="right", shrink=0.7, pad=0.15)
        plt.show()

    return fitted_image
def SM_RF(bandA, bandB, flank_mask, volc_dict, plot=False):
    '''Identify sky reference areas by repeatedly fitting a 2nd degree 2D polynomial to the
        sky pixels, and excluding any pixels which are not well represented. Take the final
        polynomial fit to the selected pixels as the background estimation.'''

    sky_mask = copy.deepcopy(flank_mask)  # Mask indicating pixels thought to be clear sky with 1s

    # I have omitted the edge mask used by Smekens et al. because we have
    # clear-corrected the images (and I think the placement of the lens/filter
    # in the PiCam camera minimises the effects at the edges).

    repeat = True
    while repeat == True:
        # Fit a 2D polynomial to the sky pixels
        masked_bandA = np.ma.masked_where(sky_mask == 0, bandA)
        polyfit_sky = polynomial_fit(masked_bandA, degree=2, plot=False)
        # Calculate the transmittance image
        transmittance = np.ma.divide(masked_bandA, polyfit_sky)

        # Exclude pixels with transmittance outwith (0.97, 1.03) from the
        # identified sky reference area mask
        prev_sky_mask = sky_mask.copy()
        sky_mask = np.where(transmittance >= 1.03, 0, sky_mask)
        sky_mask = np.where(transmittance <= 0.97, 0, sky_mask)

        if np.array_equal(sky_mask,
                          prev_sky_mask):  # If the sky mask hasn't changed (i.e all pixels are approximated within 3%)
            repeat = False
            to_mask_B = np.where(sky_mask == 0, 1, 0) + np.where(bandB == 0, 1, 0)
            masked_bandB = np.ma.masked_where(to_mask_B > 0, bandB)
            polyfit_A = polynomial_fit(masked_bandA, degree=2, plot=plot)
            polyfit_B = polynomial_fit(masked_bandB, degree=2, plot=plot)
            if plot == True:
                fig, axs = plt.subplots(ncols=3)
                u = np.max(bandA)
                l = np.min(bandA)
                axs[0].imshow(bandA, cmap="gray", vmax=u, vmin=l)
                axs[0].set_title("Band A")
                axs[1].imshow(np.where(sky_mask == 1, bandA, l), cmap="gray", vmax=u, vmin=l)
                axs[1].set_title("Selected Ref Areas")
                axs[2].imshow(polyfit_A, cmap="gray", vmax=u, vmin=l)
                axs[2].set_title("Polyfit sky estimation BandA")
                plt.show()

                fig, axs = plt.subplots(ncols=3)
                u = np.max(bandB)
                l = np.min(bandB)
                axs[0].imshow(bandB, cmap="gray", vmax=u, vmin=l)
                axs[0].set_title("Band B")
                axs[1].imshow(np.where(to_mask_B == 0, bandB, l), cmap="gray", vmax=u, vmin=l)
                axs[1].set_title("Selected Ref Areas")
                axs[2].imshow(polyfit_B, cmap="gray", vmax=u, vmin=l)
                axs[2].set_title("Polyfit sky estimation BandB")
                plt.show()
    return polyfit_A, polyfit_B


def TEST_FN(bandA, bandB, flank_mask):
    return bandA, bandB

bg_method_names = {"DD_A":DD_A,
                   "DD_R":DD_R,
                   "GL_AM":GL_AM,
                   "KA_C":KA_C,
                   "SM_RF":SM_RF}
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
