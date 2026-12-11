import cv2
import copy
import matplotlib.pyplot as plt
import numpy as np
import pyplis
import scipy
import skimage as ski
from skimage.filters.rank import entropy
from sklearn.metrics import precision_recall_curve
from skimage.morphology import disk
from sklearn.preprocessing import PolynomialFeatures
from sklearn import linear_model
from FastBilateral import *
from ScalingFunctions import min_max_scale, scale_by_percentile, hist_max_thresh, min_max_percentile
from Show import show
from RefAreaActivationFunctions import absorbance_no_scaling, diff_mvmt, relative_brightness_99p, relative_absorbance, mvmt_above_noise, abs_var, abs_diff_var, function_over_grid, ero, opening, function_over_superpixels, slic_superpixels, relative_mvmt, relative_brightness_99p_masked, relative_mvmt_above_noise

def thresholding(bandA, bandB, volcano_dictionary, plot=False, next_frame=None):
    '''A function to allow easy implementation of thresholding on channels
    commonly used in literature either manually or with Otsu's method.
    
    Channel options: bandA, difference between consecutive frames, difference taken
    with a reference image, ratio of bandA to B, or log ratio.'''

    channel = bandA

    threshold = 300

    ref_areas = np.where(channel > threshold, 1, 0)

    img_to_show = np.where(ref_areas == 1, bandA, 0)
    plt.imshow(img_to_show, cmap="gray")
    plt.colorbar()
    plt.show()

    return ref_areas


def delledonne_max_bandA(bandA, bandB, volc_dict, plot=False):
    '''Select the maximum pixel value in the band A image within a rectangular
    region at the top of the image. Select a small circular region around this
    point from which to take the average band A value. '''

    #tl = (30, 30)
    #br = (130, 618)
    tl = volc_dict["DD_tl"]
    br = volc_dict["DD_br"]
    sky_region = bandA[tl[0]:br[0] + 1, tl[1]:br[1]+1].copy()
    circle_radius = 20

    #Smooth the sky region so that noise doesn't affect the maximum
    sky_region = cv2.blur(sky_region, (5,5))

    #Set any values which overlap with the area where band B is zero to the minimum value, so that they don't get selected as the reference value
    region_bandB = bandB[tl[0]:br[0] + 1, tl[1]:br[1]+1].copy()
    sky_region = np.where(region_bandB == 0, np.min(sky_region), sky_region)

    max_flattened = np.argmax(sky_region)
    row_in_region = int(np.floor(max_flattened/sky_region.shape[1]))
    column_in_region = int(max_flattened % sky_region.shape[1])
    max_index = (tl[0] + row_in_region, tl[1] + column_in_region) #Center in numpy coordinates

    circle_mask = cv2.circle(np.zeros_like(bandA), center=(max_index[1], max_index[0]), radius=circle_radius, color=1, thickness=-1)
    circle_pixel_vals = np.where(circle_mask == 1, bandA, 0)
    circle_mean_value = np.sum(circle_pixel_vals)/np.sum(circle_mask)

    if plot == True:
        bandA_copy = bandA.copy()
        img_to_show = cv2.rectangle(bandA_copy, (tl[1], tl[0]), (br[1], br[0]), color=int(np.min(bandA_copy)))
        img_to_show = bandA_copy
        # region_to_show = cv2.circle(sky_region, center=(column_in_region, row_in_region), radius=circle_radius, color=int(np.min(sky_region)))
        img_to_show = np.where(circle_mask == 1, circle_mean_value, img_to_show)
        img_to_show = cv2.circle(img_to_show, center=(max_index[1], max_index[0]), radius=circle_radius, color=int(np.min(bandA)))
        plt.imshow(img_to_show, cmap="gray")
        plt.show()


    return circle_mask, "D-A" #Return the selected circle as the reference area

def delledonne_min_ratio(bandA, bandB, volc_dict, plot=False):
    '''Select the minimum of -ln(bandA/bandB) value within a rectangular
        region at the top of the image. Select a small circular region around this
        point from which to take the average ratio value.

        Any overlap of the selected circle with the areas where bandB=0 is removed
        from the selected region.'''

    #TODO Note: As standard I have used a rectangle with tl = (30,30), br = (130, 618).
    #But for each dictionary, if the rectngle is near to the zero-area in bandB (from registration)
    #then I move the corners so there is about 10pixels leeway on each edge.

    #tl = (30, 30)
    #br = (130, 618)
    tl = volc_dict["DD_tl"]
    br = volc_dict["DD_br"]
    circle_radius = 20

    #First mask out the edges which cause artifical high absorbance values
    bandA_copy = bandA.copy()
    bandA_copy = np.ma.masked_where(bandB==0, bandA_copy)

    #Then calculate the absorbance (without accounting for backgrounds)
    ratio = np.ma.divide(bandA_copy.astype(np.float32), bandB.astype(np.float32))
    ratio = -1 * np.ma.log(ratio)

    #Blur slightly to avoid small imperfections impacting the min value
    #Again mask out edges which are introduced by the blur
    ratio = cv2.blur(ratio, (5, 5))
    bandB_zero = np.where(bandB==0, 5, 0)
    edge_mask = cv2.blur(bandB_zero, (11, 11))
    edge_mask[:, 0:6] = 1
    edge_mask[:, -5:] = 1
    edge_mask[0:6, :] = 1
    edge_mask[-5:, :] = 1
    ratio = np.ma.masked_where(edge_mask>0, ratio)

    #Select the sky region, copying over the masked areas too
    sky_region = ratio[tl[0]:br[0] + 1, tl[1]:br[1] + 1]
    sky_region_mask = ratio.mask[tl[0]:br[0] + 1, tl[1]:br[1] + 1]
    sky_region = np.ma.masked_where(sky_region_mask, sky_region)

    #Find the minimum valued pixel
    min_flattened = np.ma.argmin(sky_region)
    row_in_region = int(np.floor(min_flattened / sky_region.shape[1]))
    column_in_region = int(min_flattened % sky_region.shape[1])
    min_index = (tl[0] + row_in_region, tl[1] + column_in_region)  # Center in numpy coordinates


    circle_mask = cv2.circle(np.zeros_like(bandA), center=(min_index[1], min_index[0]), radius=circle_radius, color=1, thickness=-1)
    circle_mask = np.where(ratio.mask, 0, circle_mask)
    circle_pixel_vals = np.where(circle_mask == 1, ratio, 0)
    circle_mean_value = np.sum(circle_pixel_vals) / np.sum(circle_mask)

    if plot == True:

        #sky_region_to_show = sky_region.copy()
        #sky_region_to_show = cv2.circle(sky_region_to_show, center=(column_in_region, row_in_region), radius=circle_radius, color=100)
        #sky_region_to_show = np.ma.masked_where(sky_region_mask, sky_region_to_show)
        #plt.imshow(sky_region_to_show, vmin=np.ma.min(sky_region), vmax=np.ma.max(sky_region))
        #plt.colorbar()
        #plt.show()

        img_to_show = copy.deepcopy(ratio)
        img_to_show = cv2.rectangle(img_to_show, (tl[1], tl[0]), (br[1], br[0]), color=100)
        img_to_show = np.where(circle_mask == 1, circle_mean_value, img_to_show)
        img_to_show = cv2.circle(img_to_show, center=(min_index[1], min_index[0]), radius=circle_radius, color=100)
        img_to_show = np.ma.masked_where(ratio.mask, img_to_show)
        plt.imshow(img_to_show, cmap="YlGnBu_r", vmin=np.ma.min(ratio), vmax=np.ma.max(ratio))
        #plt.colorbar()
        plt.show()
        #plt.imshow(bandA)
        #plt.show()
        #plt.imshow(bandB)
        #plt.show()
    return circle_mask, "D-R"

def osorio_threshold_and_connect(bandA, bandB, volcano_dictionary, plot=False):
    '''Threshold on the ratio of bandA/bandB, then select largest connected component
    of pixels to represent the plume.'''

    #Calculate bandA/bandB, masking out edges where bandB is zero or has
    #weird values introduced by the registration transformation
    bandA_copy = np.ma.masked_where(bandB == 0, copy.deepcopy(bandA))
    ratio = np.ma.divide(bandA_copy.astype(np.float32), bandB.astype(np.float32))
    ratio = np.ma.masked_where(bandA_copy.mask, bandA_copy)

    #TODO Here I have applied smoothing to avoid getting lots of small
    #connected areas - not sure if this is applied in the original paper?
    ratio = cv2.blur(ratio, (5, 5))
    bandB_zero = np.where(bandB == 0, 3, 0)
    edge_mask = cv2.blur(bandB_zero, (11, 11))
    edge_mask[:, 0:6] = 1
    edge_mask[:, -5:] = 1
    edge_mask[0:6, :] = 1
    edge_mask[-5:, :] = 1
    ratio = np.ma.masked_where(edge_mask > 0, ratio)
    plt.imshow(ratio, cmap="YlGnBu_r")
    plt.colorbar()
    plt.show()


    #TODO Threshold this ratio (how to set value?)
    threshold = np.mean(bandA) #TODO Dummy choice for now
    binary = np.where(ratio > threshold, 1, 0).astype(np.uint8)
    plt.imshow(binary, cmap='gray')
    plt.show()

    #TODO Select pixels with 8-connectivity
    n_labels, labels_im = cv2.connectedComponents(binary)
    print(n_labels)
    plt.imshow(labels_im)
    plt.colorbar()
    plt.show()

    #TODO Select largest connected component as the plume
    #TODO Everything else is reference area
    return None

def kern_low_texture_and_ratio(bandA, bandB, flank_mask, plot=False):
    '''Filter for an area of the image which is smooth (low variance) and has
    a low -ln(bandA/bandB) value.

    The division into boxes used here is based on the assumption that the pixel
    dimensions are such that that np.floor(dim/10) is divisible by 4.'''

    #Calculate the absorbance ignoring backgrounds
    #First mask out the edges which cause artifical high absorbance values,
    #Masking out the flank at the same time
    bandA_copy = copy.deepcopy(bandA)
    edge_mask = np.where(bandB==0, 0, 5)
    edge_mask = cv2.blur(edge_mask, (5, 5))
    edge_mask = np.where(flank_mask == 0, 0, edge_mask)
    edge_mask[:,0:6] = 0
    edge_mask[:,-5:] = 0
    edge_mask[0:6,:] = 0
    edge_mask[-5:,:] = 0
    bandA_copy = np.ma.masked_where(edge_mask < 5, bandA_copy)

    #Then calculate the absorbance (without accounting for backgrounds)
    ratio = np.ma.divide(bandA_copy.astype(np.float32), bandB.astype(np.float32))
    ratio = -1 * np.ma.log(ratio)

    #Define the length of each box (10% of the image height and width)
    l_h = int(np.floor(bandA.shape[1]/10))
    l_v = int(np.floor(bandA.shape[0]/10))

    means = np.empty(shape=(37,37))
    vars = np.empty(shape=(37,37))
    unmasked_prop = np.empty(shape=(37, 37)) #The proportion of the box which intersects with edge or flank
    for i in range(0, 37): #Horizontal
        for j in range(0, 37): #Vertical
            s_h = int(i * (l_h/4)) #Horizontal index of the start of the box
            s_v = int(j * (l_v/4)) #Vertical index of the start of the box
            box = ratio[s_v:s_v + l_v, s_h:s_h + l_h]
            mask = ratio.mask[s_v:s_v + l_v, s_h:s_h + l_h]
            box = np.ma.masked_where(mask, box)

            if np.array_equal(mask, np.ones_like(mask)):
                box_mean = np.nan
                var = np.nan
                prop = 0
            else:
                box_mean = np.ma.mean(box)
                unmasked_pixels = box.compressed()
                var = np.var(unmasked_pixels)
                prop = unmasked_pixels.shape[0]/(box.shape[0] * box.shape[1])

            means[j, i] = box_mean
            vars[j, i] = var
            unmasked_prop[j, i] = prop

    #Select threshold on variance:
    vars = np.ma.masked_invalid(vars)
    # Exclude any boxes which have >50% masked pixels:
    vars.mask = np.where(unmasked_prop < 0.5, 1, vars.mask)
    thresh = hist_max_thresh(vars, plot=False)[2]

    thresh_vars = np.ma.where(vars < thresh, vars, np.nan)
    means_thresh = np.ma.where(vars < thresh, means, np.nan)

    #Select the remaining rectangle with the lowest mean absorbance
    min_index = np.nanargmin(means_thresh)
    min_x = int(min_index % means_thresh.shape[1])
    min_y = int(np.floor(min_index/means_thresh.shape[1]))

    s_h = int(min_x * (l_h / 4))  # Horizontal index of the start of the box
    s_v = int(min_y * (l_v / 4))

    box_pixels = np.zeros_like(bandA)
    box_pixels[s_v:s_v + l_v, s_h:s_h + l_h] = 1
    box_pixels = np.where(flank_mask==0, 0, box_pixels)

    illustration = np.where(box_pixels==0, bandA, np.min(bandA))
    illustration = np.ma.masked_where(bandB==0, illustration)

    #Plot the image, the AA, the variance, the thresholded variance
    if plot == True:
        fig, axs = plt.subplots(ncols=2, nrows=3)
        axs[0,0].imshow(bandA, cmap="gray")
        axs[0, 0].set_title("310nm", fontsize=10)
        axs[0, 1].imshow(ratio, cmap="YlGnBu_r")
        axs[0, 1].set_title("AA", fontsize=10)
        axs[1, 0].imshow(vars, vmin=np.nanmin(vars), vmax=np.nanmax(vars))
        axs[1, 0].set_title("Variance (Grid boxes)", fontsize=10)
        axs[1, 1].imshow(thresh_vars, vmin=np.nanmin(vars), vmax=np.nanmax(vars))
        axs[1, 1].set_title("Thresholded Variance", fontsize=10)
        axs[2, 0].imshow(means_thresh, cmap="YlGnBu_r")
        axs[2, 0].set_title("Thresholded Grid-box AA", fontsize=10)
        axs[2, 1].imshow(illustration, cmap="gray")
        axs[2, 1].set_title("Selected rectangle", fontsize=10)
        plt.subplots_adjust(wspace=0, hspace=0.2)
        for row in range(0, 2):
            for col in range(0, 2):
                axs[row, col].set_xticklabels([])
                axs[row, col].set_yticklabels([])
        plt.show()

    return box_pixels, "K-SR"

def pyplis_rectangles_and_lines(bandA, plot=True, output="both"):
    '''Based on the image intensity, select three reference rectangles and
    two reference lines, and return as two separate masks.'''
    ref_params = pyplis.plumebackground.find_sky_reference_areas(bandA)

    if plot == True:
        fig, axs = plt.subplots()
        pyplis.plumebackground.plot_sky_reference_areas(bandA, ref_params, ax=axs)
        plt.show()

    lines_mask = np.zeros_like(bandA)
    lines_mask[ref_params['xgrad_line_rownum'], ref_params['xgrad_line_startcol']:ref_params['xgrad_line_stopcol']] = 1
    lines_mask[ref_params['ygrad_line_startrow']:ref_params['ygrad_line_stoprow'], ref_params['ygrad_line_colnum']] = 1

    rectangles_mask = np.zeros_like(bandA)
    rectangles_mask[ref_params['scale_rect'][1]:ref_params['scale_rect'][3], ref_params['scale_rect'][0]:ref_params['scale_rect'][2]] = 1
    rectangles_mask[ref_params['xgrad_rect'][1]:ref_params['xgrad_rect'][3],ref_params['xgrad_rect'][0]:ref_params['xgrad_rect'][2]] = 1
    rectangles_mask[ref_params['ygrad_rect'][1]:ref_params['ygrad_rect'][3],ref_params['ygrad_rect'][0]:ref_params['ygrad_rect'][2]] = 1

    if output == "lines":
        return lines_mask, "G-L"
    elif output == "rectangles":
        return rectangles_mask, "G-R"
    else:
        return np.where(lines_mask + rectangles_mask > 0, 1, 0), "G-RL"
def pyplis_background_mask(bandA, next_img, flank_mask, plot=True):
    '''Determine background pixels by thresholding on bandA intensity (threshold based
        on the reference areas) and then exclusion of pixels which are moving (based on motion est alg).'''
    bandA_obj = pyplis.image.Img(bandA[:-2, :])
    next_img_obj = pyplis.image.Img(next_img[:-2, :])
    bg_pixels = pyplis.plumebackground.find_sky_background(bandA_obj, next_img_obj, bgmodel_settings_dict=None,lower_thresh=None, apply_movement_search=True)
    #TODO Note I've removed the bottom two rows of each image because I think the fact that the
    #heights were not divisible by 4 was causing an mismatch in the dimension of the movement
    #mask returned (which is calulated using pyramids which I think downsample in multiples of 4)
    #I replace these rows with zeros, as the flank is masked out anyway
    bg_pixels = np.concatenate([bg_pixels, np.zeros((2, bg_pixels.shape[1]))], axis=0)

    if plot == True:
        fig, axs = plt.subplots(ncols=2)
        axs[0].imshow(bandA, cmap="gray")
        axs[1].imshow(np.where(bg_pixels==1, bandA, np.min(bandA)), cmap="gray")
        plt.show()

        '''
        img_to_save = np.where(bg_pixels==1, bandA, np.min(bandA))
        img_to_save = np.where(flank_mask == 0, np.min(bandA), img_to_save)
        img_to_save_large = cv2.resize(img_to_save, (1296, 972), interpolation=cv2.INTER_CUBIC)
        plt.imshow(img_to_save_large[20:890, 20:1170], cmap="gray")
        plt.axis("off")
        plt.savefig("C:/Users/ggp24ash/Documents/Cotopaxi_2023-09-01T133425_G_AT.png", dpi=500, bbox_inches='tight', pad_inches=0)
        plt.show()
        '''

    return bg_pixels, "G-AT"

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

def smekens_repeated_fitting(bandA, flank_mask, plot=False):
    '''Identify sky reference areas by repeatedly fitting a 2nd degree 2D polynomial to the
    sky pixels, and excluding any pixels which are not well represented. '''

    sky_mask = copy.deepcopy(flank_mask) #Mask indicating pixels thought to be clear sky with 1s

    #I have omitted the edge mask used by Smekens et al. because we have
    #clear-corrected the images (and I think the placement of the lens/filter
    # in the PiCam camera minimises the effects at the edges).

    repeat = True
    while repeat == True:
        #Fit a 2D polynomial to the sky pixels
        masked_bandA = np.ma.masked_where(sky_mask==0, bandA)
        polyfit_sky = polynomial_fit(masked_bandA, degree=2, plot=False)
        #Calculate the transmittance image
        transmittance = np.ma.divide(masked_bandA, polyfit_sky)

        #Exclude pixels with transmittance outwith (0.97, 1.03) from the
        #identified sky reference area mask
        prev_sky_mask = sky_mask.copy()
        sky_mask = np.where(transmittance >= 1.03, 0, sky_mask)
        sky_mask = np.where(transmittance <= 0.97, 0, sky_mask)

        if np.array_equal(sky_mask, prev_sky_mask): #If the sky mask hasn't changed (i.e all pixels are approximated within 3%)
            repeat = False
            if plot == True:
                fig, axs = plt.subplots(ncols=3)
                u = np.max(bandA)
                l = np.min(bandA)
                axs[0].imshow(bandA, cmap="gray", vmax=u, vmin=l)
                axs[0].set_title("Band A")
                axs[1].imshow(np.where(sky_mask == 1, bandA, l), cmap="gray", vmax=u, vmin=l)
                axs[1].set_title("Selected Ref Areas")
                axs[2].imshow(polyfit_sky, cmap="gray", vmax=u, vmin=l)
                axs[2].set_title("Polyfit sky estimation")
                plt.show()

                '''
                img_to_save = np.where(sky_mask == 1, bandA, np.min(bandA))
                img_to_save_large = cv2.resize(img_to_save, (1296, 972), interpolation=cv2.INTER_CUBIC)
                plt.imshow(img_to_save_large[20:890, 20:1170], cmap="gray")
                plt.axis("off")
                plt.savefig("C:/Users/ggp24ash/Documents/Cotopaxi_2023-09-01T133425_S_RF.png", dpi=500,
                            bbox_inches='tight', pad_inches=0)
                plt.show()
                '''
    return sky_mask, "S-RF"

def rough_AA(bandA, bandB, edge_mask):
    bandA_copy = np.ma.masked_where(edge_mask > 0, bandA)
    ratio = np.ma.divide(bandA_copy.astype(np.float32), bandB.astype(np.float32))
    ratio = -1 * np.ma.log(ratio)
    return ratio



def grid_sd(image):
    '''Return a gridded image showing the standard deviation in each rectangle
    of the original image, with any rectagles overlapping > 50% with masked
    areas excluded.'''

    box_size = 20

    nv = int(np.floor(image.shape[0]/box_size))
    nh = int(np.floor(image.shape[1]/box_size))

    result_img = np.ones_like(image) * 100
    unmasked_perc = np.zeros_like(image)

    for i in range(1, nv + 1):
        for j in range(1, nh + 1):
            box = image[(i-1) * box_size: i * box_size, (j-1)*box_size:j* box_size]
            box = np.ma.masked_where(image[(i-1) * box_size: i * box_size, (j-1)*box_size:j* box_size].mask, box)
            box_sd = np.ma.std(box)
            result_img[(i-1) * box_size: i * box_size, (j-1)*box_size:j* box_size] = box_sd

            n_unmasked = box.compressed().shape[0]
            unmasked_prop = n_unmasked/(box_size * box_size)
            unmasked_perc[(i - 1) * box_size: i * box_size, (j - 1) * box_size:j * box_size] = unmasked_prop

    #Mask out edges which are not covered by a box, or edges which are masked in the original image
    new_mask = np.where(result_img == 100, 1, image.mask)
    #Mask out boxes for which less than 50% is unmasked
    new_mask = np.where(unmasked_perc < 0.5, 1, new_mask)
    result_img = np.ma.masked_where(new_mask, result_img)
    return result_img

def custom_grid_mean(sequence, sequence_B, flank_mask, edge_mask, to_mask, smoothing_grid_size=50):
    scaled_brightness, method_name = relative_brightness_99p(sequence[0])
    absorbance, method_name = relative_absorbance(sequence[0], sequence_B[0], flank_mask)
    movement, method_name = mvmt_above_noise(sequence[0], sequence[1], sequence[2], flank_mask)
    abv, method_name = abs_var(sequence[0], sequence_B[0], grid_size=30, flank_mask=flank_mask,
                               to_mask=to_mask)
    adv, method_name = abs_diff_var(sequence, sequence_B, grid_size=30, edge_mask=edge_mask,
                                    to_mask=to_mask)

    #### Combine the channels to form the activation
    ref_activ = (0.5 * scaled_brightness) + (-0.5 * absorbance) + (-1 * movement) + (-1 * abv) + (-1 * adv)

    ref_activ = np.ma.masked_where(to_mask > 0, ref_activ)

    smoothed_activ = function_over_grid(ref_activ, grid_size=smoothing_grid_size, function="mean", nan_fill=0, max_masked_prop=0.90,
                       plot=False)

    ref_areas = np.where(activation > hist_max_thresh(activation, plot=False)[2], 1, 0)

    return ref_areas, "C_GM"

def custom_bilateral_smoothed(sequence, sequence_B, flank_mask, edge_mask, to_mask, ground_truth):
    scaled_brightness, method_name = relative_brightness_99p(sequence[0])
    absorbance, method_name = relative_absorbance(sequence[0], sequence_B[0], flank_mask)
    movement, method_name = mvmt_above_noise(sequence[0], sequence[1], sequence[2], flank_mask)
    #rel_mvmt, method_name = relative_mvmt(sequence[0], sequence[1], sequence[2], flank_mask)
    #show(rel_mvmt)
    abv, method_name = abs_var(sequence[0], sequence_B[0], grid_size=30, flank_mask=flank_mask,
                               to_mask=to_mask)
    adv, method_name = abs_diff_var(sequence, sequence_B, grid_size=30, edge_mask=edge_mask,
                                    to_mask=to_mask)

    #### Combine the channels to form the activation
    ref_activ = (0.5 * scaled_brightness) + (-0.5 * absorbance) + (-1 * movement) + (-1 * abv) + (-1 * adv)

    ref_activ = np.ma.masked_where(to_mask > 0, ref_activ)
    #show(ref_activ)

    ref_img = (scaled_brightness * 100).astype(np.uint8)
    ref_img = np.where(ref_activ.mask, -100, ref_img)
    smoothed_activ = cross_bilateral_filter_fast(ref_activ, ref_img=ref_img, sigma_s=80, sigma_r=40, sa_s=10, sa_r=5)
    #ref_smoothed = ero(ref_activ, 20, mask_out=to_mask, plot=False)
    #sp = slic_superpixels(sequence[0], sequence_B[0], np.zeros_like(sequence[0]), k=80, comp=10, to_mask=to_mask,
    #                      plot=True)

    #ref_smoothed = function_over_superpixels(sp, ref_activ, plot=False)
    #show(smoothed_activ)
    smoothed_activ = np.ma.masked_where(ref_activ.mask, smoothed_activ)

    #thresh = hist_max_thresh(smoothed_activ, plot=True)[0]
    thresh = 0
    #optimal_thresh = optimal_thresholding(smoothed_activ, ground_truth, flank_mask, sequence_B[0], plot=True)
    #thresh = histogram_peak_thresholding(smoothed_activ, ground_truth, flank_mask, sequence_B[0], plot=True)
    ref_areas = np.where(smoothed_activ > thresh, 1, 0)
    #show(ref_areas)

    return ref_areas, "C-CB"

def interval_per_threshold_plot(activation, value_channel):
    '''Make a plot of the 95th percentile value range of activated pixel values,
    when the threshold is varied.'''
    show(activation)

    min_t = np.nanmin(activation.compressed())
    max_t = np.nanmax(activation.compressed())
    thresholds = np.linspace(min_t, max_t, num=10)

    if np.ma.isMaskedArray(value_channel):
        mask = value_channel.mask.copy()
    else:
        mask = np.zeros_like(value_channel)

    lower_bound = []
    upper_bound = []
    for t in thresholds:
        new_mask = np.where(activation > t, 1, mask)
        #show(np.where(activation > t, 1, 0))
        activated_pixels = np.ma.masked_where(new_mask, value_channel)
        activated_values = activated_pixels.compressed()
        lower = np.percentile(activated_values, 2.5)
        lower_bound.append(lower)
        upper = np.percentile(activated_values, 97.5)
        upper_bound.append(upper)

    fig, axs = plt.subplots()
    axs.plot(thresholds, lower_bound)
    axs.plot(thresholds, upper_bound)
    axs.set_xlabel("Threshold")
    axs.set_ylabel("95% Interval")
    #plt.show()

def custom_normalised_channels(sequence, sequence_B, flank_mask, edge_mask, to_mask, ground_truth):
    '''If we scale each input channel to range [0,1] we would hope to get a
    bimodal distribution where plume and background pixels can be separated.'''
    scaled_brightness, method_name = relative_brightness_99p_masked(sequence[0], flank_area=np.where(flank_mask == 0, 1, 0))
    absorbance, method_name = relative_absorbance(sequence[0], sequence_B[0], flank_mask)
    #show(absorbance)
    c, l, r = hist_max_thresh(np.ma.masked_where(to_mask > 0, absorbance), plot=True)
    #absorbance = min_max_scale(absorbance)
    movement, method_name = mvmt_above_noise(sequence[0], sequence[1], sequence[2], flank_mask)
    rel_mvmt, method_name = relative_mvmt(sequence[0], sequence[1], sequence[2], flank_mask)
    rel_mvmt = min_max_scale(rel_mvmt)
    abv, method_name = abs_var(sequence[0], sequence_B[0], grid_size=30, flank_mask=flank_mask,
                               to_mask=to_mask)
    abv = min_max_scale(abv)
    adv, method_name = abs_diff_var(sequence, sequence_B, grid_size=30, edge_mask=edge_mask,
                                    to_mask=to_mask)
    adv = min_max_scale(adv)

    #### Combine the channels to form the activation
    ref_activ = (1 * scaled_brightness) + (-1 * absorbance) + (-1 * rel_mvmt) + (-1 * abv) + (-1 * adv)
    #ref_activ = scaled_brightness * -absorbance - rel_mvmt

    ref_activ = np.ma.masked_where(to_mask > 0, ref_activ)

    #TODO Smoothing
    ref_activ = ero(ref_activ, 20, mask_out=to_mask, plot=False)

    #interval_per_threshold_plot(ref_activ, absorbance)

    #otsu = ski.filters.threshold_otsu(ref_activ.compressed())
    perc = np.percentile(ref_activ.compressed(), 95)
    predicted_bg = np.where(ref_activ > 0, 1, 0)

    if 1 < 1:  # Plot the selected background regions
        fig, axs = plt.subplots(nrows=2, ncols=4, figsize=(16, 8))
        axs[0, 0].imshow(-1 * absorbance, cmap="gray")
        axs[0, 0].set_title("Absorbance", fontsize=14)
        axs[1, 0].imshow(scaled_brightness, cmap="gray", vmax=1, vmin=0)
        axs[1, 0].set_title("Brightness", fontsize=14)
        axs[0, 1].imshow(-1 * rel_mvmt, cmap="gray", vmax=0, vmin=-1)
        axs[0, 1].set_title("Movement", fontsize=14)
        axs[1, 1].imshow(ref_activ, vmax=1, vmin=-1)
        axs[1, 1].set_title("Total Activation", fontsize=14)
        axs[0, 2].imshow(-1 * abv, cmap="gray", vmax=0, vmin=-1)
        axs[0, 2].set_title("Absorbance Var", fontsize=14)
        axs[1, 2].imshow(predicted_bg, cmap="gray", vmax=1, vmin=0)
        axs[1, 2].set_title("Thresholded", fontsize=14)
        axs[0, 3].imshow(-1 * adv, cmap="gray", vmax=0, vmin=-1)
        axs[0, 3].set_title("Abs Diff Var", fontsize=14)
        axs[1, 3].imshow(ground_truth, cmap="gray", vmax=1, vmin=0)
        axs[1, 3].set_title("GT Background", fontsize=14)

        for row in range(0, 2):
            for col in range(0, 4):
                axs[row, col].set_axis_off()
        plt.tight_layout()
        plt.subplots_adjust(hspace=0.05)
        plt.show()

    #optimal_thresholding(ref_activ, ground_truth, flank_mask, sequence_B[0],  extra_thresh_to_plot=otsu, plot=False)

    return predicted_bg


def custom_for_zero_threshold(sequence, sequence_B, flank_mask, edge_mask, to_mask, ground_truth, image_name):

    #TODO Ideas To Try:
    #- Threshold on brightness, this works relatively well in a lot of cases
    #- Theshold on abosrbance relative to the noise level in the image (see email from Tom)

    #Starting point - prioritize the brightest pixels
    scaled_brightness, method_name, lower, upper = relative_brightness_99p_masked(sequence[0], flank_area=np.where(flank_mask == 0, 1, 0))
    scaled_brightness = np.ma.masked_where(to_mask > 0, scaled_brightness)


    #We want to exclude high absorbance values and/or medium absorbance values which are large relative to that image
    #absorbance, method_name = relative_absorbance(sequence[0], sequence_B[0], flank_mask)
    absorbance, method_name = absorbance_no_scaling(sequence[0], sequence_B[0], flank_mask)
    absorbance = np.ma.masked_where(to_mask > 0, absorbance)
    c, l, r = hist_max_thresh(absorbance, plot=False)
    thresh_abs = np.where(absorbance > r, 1, 0)
    scaled_absorbance = min_max_percentile(absorbance, 99)

    #TODO Identify the variance in the smoothest grid square and take this as an estimate of noise level
    #Then absorbance above this level should be thresholded
    shifted_absorbance = absorbance - np.nanmin(absorbance)
    smoothness = function_over_grid(shifted_absorbance, grid_size=20, function="range", nan_fill=0, max_masked_prop=0.30,
                       plot=True)
    smoothness = np.ma.masked_where(smoothness == 0, smoothness)
    noise_thresh = np.ma.min(smoothness)
    abs_above_noise = np.where(shifted_absorbance > noise_thresh, 1, 0)
    show(abs_above_noise)

    darkness = 1 - scaled_brightness
    darkness = np.ma.masked_where(to_mask > 0, darkness)
    total_darkness = np.ma.sum(darkness)
    darkness = darkness/total_darkness


    abv, method_name = abs_var(sequence[0], sequence_B[0], grid_size=30, flank_mask=flank_mask,
                               to_mask=to_mask)


    adv, method_name = abs_diff_var(sequence, sequence_B, grid_size=30, edge_mask=edge_mask,
                                    to_mask=to_mask)

    mvmt, method_name = relative_mvmt_above_noise(sequence[0], sequence[1], sequence[2], flank_mask)
    scaled_mvmt = min_max_percentile(mvmt, 99)

    all_mvmt = diff_mvmt(sequence[0], sequence[1], sequence[2])[0]
    all_mvmt_scaled = np.ma.masked_where(to_mask > 0, all_mvmt)
    all_mvmt_scaled = min_max_percentile(all_mvmt_scaled, 99)
    abs_mvmt = all_mvmt_scaled * scaled_absorbance

    #Custom 2
    total = scaled_brightness - absorbance * scaled_absorbance - thresh_abs - absorbance - scaled_absorbance - scaled_mvmt
    #total = scaled_brightness - thresh_abs
    scaled_total = 1 - min_max_percentile(total, 99)
    total_2 = total - scaled_total

    predicted_bg = np.where(total_2 > 0, 1, 0)
    predicted_bg = np.where(to_mask > 0, 0, predicted_bg)

    #smoothed = ero(predicted_bg, r=2, mask_out=to_mask)
    '''
    fig, axs = plt.subplots(ncols=4, nrows=3)
    axs[0, 0].imshow(scaled_brightness, cmap="gray", vmax=1, vmin=0)
    axs[0, 0].set_title("Scaled brightness", fontsize=10)
    axs[0, 1].imshow(absorbance, cmap="gray", vmax=1, vmin=0)
    axs[0, 1].set_title("Absorbance", fontsize=10)
    axs[0, 2].imshow(scaled_absorbance, cmap="gray", vmax=1, vmin=0)
    axs[0, 2].set_title("Scaled Absorbance", fontsize=10)
    axs[0, 3].imshow(thresh_abs, cmap="gray", vmax=1, vmin=0)
    axs[0, 3].set_title("Thresh Absorbance", fontsize=10)
    axs[1, 0].imshow(all_mvmt_scaled, cmap="gray", vmax=1, vmin=0)
    axs[1, 0].set_title("Rel movement", fontsize=10)
    axs[1, 1].imshow(scaled_mvmt, cmap="gray", vmax = 1, vmin=0)
    axs[1, 1].set_title("High Movement", fontsize=10)
    axs[1, 2].imshow(abv, cmap="gray", vmax=1, vmin=0)
    axs[1, 2].set_title("Abs Var", fontsize=10)
    axs[1, 3].imshow(adv, cmap="gray", vmax=1, vmin=0)
    axs[1, 3].set_title("Abs Diff Var", fontsize=10)
    axs[2, 0].imshow(total, cmap="gray")
    axs[2, 0].set_title("Activation", fontsize=10)
    axs[2, 1].imshow(scaled_total, cmap="gray")
    axs[2, 1].set_title("High-Activation", fontsize=10)
    axs[2, 2].imshow(predicted_bg)
    axs[2, 2].set_title("Thresholded", fontsize=10)
    axs[2, 3].imshow(ground_truth)
    axs[2, 3].set_title("Ground Truth", fontsize=10)

    for row in range(0, 3):
        for col in range(0, 4):
            axs[row, col].set_axis_off()
    plt.tight_layout()
    #plt.savefig("C:/Users/ggp24ash/Documents/Scratch Data/BackgroundRefAreaSelection/CVFolds/Custom/ExampleVisualised/" + image_name)
    #plt.close()
    #plt.show()
    '''

    return predicted_bg


def optimal_thresholding(predictions, ground_truth, flank_mask, bandB,  extra_thresh_to_plot, plot=True):
        '''Calculate the histogram of the acivation values. Draw the optimal threshold which is obtained
        by thresholding at the 99% precision point on the P-R curve. '''

        #Identify threshold at 99% precision:
        p = copy.deepcopy(predictions)
        gt = copy.deepcopy(ground_truth)
        to_mask = np.where(flank_mask == 1, 0, 1)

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
        precisions, recalls, thresholds = precision_recall_curve(y_true=gt.compressed(), y_score=p.compressed())

        #Select the threshold that gives the best recall at at least 99% precision
        thresholds = np.concat([thresholds, np.array([np.max(predictions)])])
        rel_indexes = [i for i in range(len(recalls)) if precisions[i] > 0.99]
        rel_recalls = [recalls[ri] for ri in rel_indexes]
        rel_thresholds = [thresholds[ti] for ti in rel_indexes]
        max_index = np.argmax(rel_recalls)
        corr_threshold = rel_thresholds[max_index]

        #Now calculate and plot the histogram:
        n_bins = 30
        values = predictions.compressed()
        counts, bins = np.histogram(values, n_bins, [np.nanmin(values), np.nanmax(values)])
        bin_length = np.abs(np.nanmax(values) - np.nanmin(values)) / n_bins

        max_bin_index = np.argmax(counts)  # Index of tallest bin (starting from 0)
        rhs_boundary = bins[max_bin_index + 1]
        center = rhs_boundary - bin_length / 2
        lhs_boundary = rhs_boundary - bin_length

        if plot == True:
            #bin_centers = np.linspace(bin_length / 2, bin_length * (n_bins - 1 + 0.5), n_bins)
            plt.stairs(counts, bins)
            #plt.scatter(bin_centers, np.ones_like(bin_centers))
            #plt.axvline(x=rhs_boundary, c="blue")
            #plt.axvline(x=center, c="blue")
            #plt.axvline(x=lhs_boundary, c="blue")
            plt.axvline(corr_threshold, c="red")
            plt.axvline(extra_thresh_to_plot, c="orange")
            plt.show()
            #show(predictions)

        return corr_threshold

def histogram_peak_thresholding(predictions, ground_truth, flank_mask, bandB, plot=True):
        '''Calculate the histogram of the acivation values. Draw the optimal threshold which is obtained
        by thresholding at the 99% precision point on the P-R curve. '''

        #Identify threshold at 99% precision:
        show(predictions)
        p = copy.deepcopy(predictions)
        gt = copy.deepcopy(ground_truth)
        to_mask = np.where(flank_mask == 1, 0, 1)

        bandB_zero_mask = np.where(bandB == 0, 5, 0)
        edge_mask = cv2.blur(bandB_zero_mask, (11, 11))
        edge_mask[:, 0:6] = 1
        edge_mask[:, -5:] = 1
        edge_mask[0:6, :] = 1
        edge_mask[-5:, :] = 1
        to_mask += edge_mask

        if np.ma.isMaskedArray(p):
            to_mask += p.mask.astype(np.uint8)

        p = np.ma.masked_where(to_mask > 0, p)
        gt = np.ma.masked_where(to_mask > 0, gt)

        #Determine the optimal threshold using the ground truth (for reference)
        precisions, recalls, thresholds = precision_recall_curve(y_true=gt.compressed(), y_score=p.compressed())

        # Select the threshold that gives the best recall at at least 99% precision
        thresholds = np.concat([thresholds, np.array([np.max(predictions)])])
        rel_indexes = [i for i in range(len(recalls)) if precisions[i] > 0.99]
        rel_recalls = [recalls[ri] for ri in rel_indexes]
        rel_thresholds = [thresholds[ti] for ti in rel_indexes]
        max_index = np.argmax(rel_recalls)
        corr_threshold = rel_thresholds[max_index]

        #Now calculate and plot the histogram:
        n_bins = 30
        values = predictions.compressed()
        counts, bins = np.histogram(values, n_bins, [np.nanmin(values), np.nanmax(values)])
        bin_length = np.abs(np.nanmax(values) - np.nanmin(values)) / n_bins

        peaks, properties = scipy.signal.find_peaks(counts, height=1000, width=bin_length/2)

        #max_bin_index = np.argmax(counts)  # Index of tallest bin (starting from 0)
        #rhs_boundary = bins[max_bin_index + 1]
        #center = rhs_boundary - bin_length / 2
        #lhs_boundary = rhs_boundary - bin_length

        if plot == True:
            bin_centers = np.linspace(bins[0] + bin_length / 2, bins[0] + bin_length * (n_bins - 1 + 0.5), n_bins)
            plt.stairs(counts, bins)
            #plt.scatter(bin_centers, np.ones_like(bin_centers))
            #for peak in peaks:
            #    plt.axvline(bin_centers[peak])
            #if len(peaks) > 0:
            #    rhs_peak_index = peaks[-1] #Index of the bin corr to the rhs peak
            #    peak_lhs = properties["left_ips"][-1] * bin_length + bins[0]
            #    plt.axvline(bin_centers[rhs_peak_index], c="orange")
            #    plt.axvline(peak_lhs, c="orange")
            otsu = ski.filters.threshold_otsu(values)
            plt.axvline(otsu, c="purple")
            plt.axvline(corr_threshold, c="red")
            plt.show()
            show(predictions)

        return 0
