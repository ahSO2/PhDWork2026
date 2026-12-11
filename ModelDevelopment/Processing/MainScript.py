import matplotlib.pyplot as plt
from BackgroundMethods import *
from DataClasses import *
import json
import matplotlib.pyplot as plt
import numpy as np

#TODO Maybe adapt code to iterate over all band A samples, regardless of bandB match
#TODO That way the bandA timestep images can be used if they are available


############################## Setup variables ####################################
Reventador_2022_dictionary = {"volcano_dictionary_name":"Reventador2022",
                              "volcano_name":"Reventador",
                              "sig_figs_for_dark_ss":2,
                              'dark_path_A': "C:/Users/ggp24ash/Documents/Main Datasets/fromSharedDrive/Darks/Reventador_Band_A",
                              'dark_path_B': "C:/Users/ggp24ash/Documents/Main Datasets/fromSharedDrive/Darks/Reventador_Band_B",
                              'clear_sky_path_A': "C:/Users/ggp24ash/Documents/Main Datasets/fromSharedDrive/SelectedClears/Reventador/2022-04-07T200435_fltrA_1ag_3499986ss_Plume_DarkCorrected.png",
                              'clear_sky_path_B': "C:/Users/ggp24ash/Documents/Main Datasets/fromSharedDrive/SelectedClears/Reventador/2022-04-07T200435_fltrB_1ag_400000ss_Plume_DarkCorrected.png",
                              'registration_points_A': np.float32([[377,438], [120,352], [186,274], [605,408]]), #Note coord order is opposite to numpy indexing
                              'registration_points_B': np.float32([[372,450], [110,363], [177,283], [608,421]]),
                              'sensor_marks_mask_A': "C:/Users/ggp24ash/Documents/Main Datasets/PlumeSegmentation/SensorMarkMasks/Reventador_2022A.png",
                              'sensor_marks_mask_B': "None",
                              'flank_mask_path': "C:/Users/ggp24ash/Documents/Main Datasets/PlumeSegmentation/FlankMasks/Reventador2022FlankMask.png",
                              'cam_lat': -0.073421,
                              'cam_lon': -77.617984,
                              'cam_height': 1.75, #Camera height in m (typically 1-1.5m but varies between camera installation)
                              'ref_lat':-0.0804836, #Coordinates of a reference point in the image used to find the camera angle (here I use the edge of the crater)
                              'ref_lon':-77.6571622,
                              'ref_pixel_coords':(167, 355),#TODO Maybe select a bit more precisely
                              'crater_lat':-0.0806186, #Coordinates of the center of the crater (used to define the distance of the image plane from the camera)
                              'crater_lon':-77.6578386,
                              "DD_tl": (30, 30),
                              "DD_br": (130, 605)
                              }

camera_dictionary = {'res':(486, 648),
                     'FOV_angle':(21, 28)}

geom_data = {'plume_dir_azim': None #TODO currently not used in my code #Direction of the plume (based on wind direction).
             }

config = {"background_method":"SM_RF",
          "AA_correction":None,
          "velocity_method":"ones",
          "mins_for_calib":30,
          #"spectrometer_CFOV":None,
          "spectrometer_CFOV":(224, 307)} #Result of running correlation on Seq1 data

data_path = "E:/Reventador/2022/2022-04-24/Seq_1"
config["save_folder"] = "C:/Users/ggp24ash/Documents/Scratch Data/Processing/" + config["background_method"] + "/"

######################## Processing ########################################
reventador_sequence = Sequence()
reventador_sequence.img_shape = camera_dictionary['res']
reventador_sequence.set_volcano_dictionary(Reventador_2022_dictionary)
reventador_sequence.initialise_and_match_full_sequence(data_path)

cam_geom = CameraGeometry(Reventador_2022_dictionary, camera_dictionary)
cam_geom.calculate_camera_angle()
cam_geom.calculate_CFOV_location()
cam_geom.plot_camera_geometry()
cam_geom.calculate_pixel_sizes(plot=False)
reventador_sequence.set_cam_geom(cam_geom)
reventador_sequence.set_integration_circle(c=(330, 171), r=100, plot=False)

#Apply quality models for the whole sequence, and save the predictions to two arrays.
#This is run by loading batches of images at a time, to avoid overwhelming the memory.
reventador_sequence.requested_timesteps = [10, -10, 60, -60] #Define timesteps to be used when reading temporal data
reventador_sequence.match_timestep_images()
#reventador_sequence.apply_quality_models(chunk_size=20)

#Identify the spectrometer FOV, based on selected good quality images
reventador_sequence.read_spectrometer_data("E:/Reventador/2022/2022-04-24/Seq_1/Processed_spec_2026-09-10T141341/doas_results_2022-04-24T140025.csv")
if config["spectrometer_CFOV"] == None:
    reventador_sequence.select_and_read_indexes_for_spectrometer_FOV_match(indexes=np.arange(74, 247).tolist()) #Indexes of a period in Rev2022-04-24 Seq1 with lofting plume
    #reventador_sequence.select_and_read_indexes_for_spectrometer_FOV_match(indexes=[8, 17, 18, 25])
    reventador_sequence.estimate_backgrounds(method=config["background_method"])
    reventador_sequence.calculate_absorbance(correction=None)
    reventador_sequence.find_spectrometer_FOV(s=1, plot=True)
else: #Or set a known spectrometer FOV:
    reventador_sequence.spec_CFOV = config["spectrometer_CFOV"]

#Iterate over each image, determining the data to load based on
#the surrounding samples needed for the calibration for that image
for i in range(0, len(reventador_sequence.bandA_names) - 1):
#for i in range(0, 202):
    print("Processing image: " + str(i) )
    reventador_sequence.iterate(b=i, mins=config["mins_for_calib"])
    #reventador_sequence.view_current_chunk(band="B", timesteps=[-10, 10])
    #Update the backgrounds, and calculate the absorbance for the new chunk (copying over any that were already calculated in the previous)
    reventador_sequence.estimate_backgrounds(method_name=config["background_method"], plot=False)
    reventador_sequence.calculate_absorbance(correction=config["AA_correction"])
    reventador_sequence.calculate_calibration_curve(plot=False)
    reventador_sequence.calibrate_AA()
    reventador_sequence.convert_molecules_to_mass()
    reventador_sequence.estimate_velocity_2D(i=i, method=ones, plot=False)
    reventador_sequence.calculate_flux(i=i, plot=False)
    if i % 100 == 0 or i == len(reventador_sequence.bandA_names) - 2:
        reventador_sequence.save_results(folder_path=config["save_folder"], i=i)
        with open(config["save_folder"] + "config.json", 'w') as f:
            json.dump(config, f)








