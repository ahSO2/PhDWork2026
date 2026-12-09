'''Read results from each sub-folder within given folder and make a comparison plot.'''
import os
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as md
import pandas as pd

from HelperFunctions import *

folder = "C:/Users/ggp24ash/Documents/Scratch Data/Processing/"
def compare_ICAs(folder):
    cm = 1 / 2.54
    fig, ax = plt.subplots(figsize=(24 * cm, 8 * cm))
    plot_index = 0
    for subfolder_name in os.listdir(folder):
        #Select the name for the combination
        label = subfolder_name

        #Read the data for that combination
        results_df = pd.read_csv(folder + subfolder_name + "/ProcessedData.csv")
        datetime_text = results_df["Datetime"]
        datetimes = datetime_text.apply(map_datetime_text_to_object)
        ICAs = results_df["IntColAm_kgm^-1"]

        #Plot with that label
        ax.plot(datetimes, ICAs, label=label)
        if plot_index == 0:
            ax.xaxis.set_major_formatter(md.DateFormatter('%H:%M'))
            ax.set_xlim([datetimes[0], datetimes[datetimes.shape[0] - 1]])
            ax.set_xlabel("Time (UTC)", fontsize=10)
            ax.set_ylabel("Int. Col. Am. (kg/m)", fontsize=10)
        plot_index += 1
    plt.legend()
    plt.show()


compare_ICAs(folder)
