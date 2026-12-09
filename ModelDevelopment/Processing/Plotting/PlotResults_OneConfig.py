'''Read the results dataframe and make plots.'''
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as md
import pandas as pd

path = "C:/Users/ggp24ash/Documents/Scratch Data/Processing/DD_A/ProcessedData.csv"

def plot_column_amounts(values, times):
    cm = 1 / 2.54
    fig, ax = plt.subplots(figsize=(24*cm, 8*cm))
    ax.plot(times, values)
    ax.xaxis.set_major_formatter(md.DateFormatter('%H:%M'))
    ax.set_xlim([times[0], times[times.shape[0] - 1]])
    ax.set_xlabel("Time (UTC)", fontsize=10)
    ax.set_ylabel("Int. Col. Am. (kg/m)", fontsize=10)
    plt.show()

def plot_calibration_fit(r_vals, times):
    cm = 1 / 2.54
    fig, ax = plt.subplots(figsize=(24 * cm, 8 * cm))
    ax.plot(times, r_vals)
    ax.xaxis.set_major_formatter(md.DateFormatter('%H:%M'))
    ax.set_xlim([times[0], times[times.shape[0] - 1]])
    ax.set_xlabel("Time (UTC)", fontsize=10)
    ax.set_ylabel("Pearson Coeff", fontsize=10)
    plt.show()

    '''
    ax1.fill_between(times, manual_precip_vals, alpha=0.4, color="#298c8c")
    ax1.fill_between(times, manual_cloud_vals, alpha=0.2, color="#800074")
    ax1.set_yticks([0, 0.2, 0.6, 0.8, 1], labels=["No", "Minor", "Not Calc", "In Calc", "Very"])
    ax1.set_ylim([-0.05, 1.05])
    ax1.tick_params(axis='both', which='major', labelsize=7)

    ax = ax1.twinx()
    ax.xaxis.set_major_formatter(md.DateFormatter('%H:%M'))
    ax.set_xlim([times[0], times[times.shape[0] - 1]])
    #ax.set_xlim(datetime(2022, 4, 24, 17, 0, 0), times[times.shape[0] - 1])

ax.set_ylim([-0.05,1.05])
ax.tick_params(axis='both', which='major', labelsize=7)
ax.plot(times, precip_predictions, color="#298c8c", label="precipiation", linewidth=1)
ax.plot(times, cloud_predictions, color="#800074", label="cloud", linewidth=1)
ax1.plot(times, np.ones_like(precip_predictions) * 0.5, color="#d44608", linestyle="--")

if 'other' in df.columns:
    other_flag = np.array(df["other"]).reshape(df.shape[0])
    other_flag = np.where(other_flag == "Yes", 1, 0)
    flagged_indexes = np.where(other_flag == 1)[0]
    flagged_times = times[flagged_indexes]
    ax1.vlines(flagged_times, ymin=0, ymax=1, colors=["orange"] * flagged_times.shape[0], lw=1, alpha=1,
              label="Other")

box = ax.get_position()
ax.set_position([box.x0, box.y0, box.width * 0.8, box.height * 0.8])
ax1.set_position([box.x0, box.y0, box.width * 0.8, box.height * 0.8])

leg = ax.legend(loc='center left', bbox_to_anchor=(1.1, 0.75), fontsize=10, title="Target Variable")
#ax.legend(fontsize=10, title="Target Variable")

ax.set_ylabel("Index Value", fontsize=10)
ax1.set_xlabel("Time (UTC)", fontsize=10)
ax1.set_ylabel("True Class", fontsize=10)
plt.savefig("FullDayPlots/" + day_path.split("/")[-1][:-5] + ".jpg", dpi=300, bbox_inches="tight",
    pad_inches=0.5*cm,)
plt.show()
'''
def map_datetime_text_to_object(text):
    date_string = text.split(" ")[0]
    year = date_string.split("-")[0]
    month = date_string.split("-")[1]
    day = date_string.split("-")[2]
    time_string = text.split(" ")[1]
    hours = time_string.split(":")[0]
    minutes = time_string.split(":")[1]
    seconds = time_string.split(":")[2]
    datetime_obj = datetime(int(year), int(month), int(day), int(hours),
                            int(minutes), int(seconds))
    return datetime_obj


results_df = pd.read_csv(path)
datetime_text = results_df["Datetime"]
datetimes = datetime_text.apply(map_datetime_text_to_object)
ICAs = results_df["IntColAm_kgm^-1"]
pearson_coeff = results_df["Calib_r"]

plot_column_amounts(ICAs, datetimes)
plot_calibration_fit(pearson_coeff, datetimes)


