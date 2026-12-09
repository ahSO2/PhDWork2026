import pandas as pd
from scipy.stats import pearsonr
import numpy as np

K = pd.read_csv("C:/Users/ggp24ash/Documents/Scratch Data/Processing/KA_C/ProcessedData.csv")
D = pd.read_csv("C:/Users/ggp24ash/Documents/Scratch Data/Processing/DD_A/ProcessedData.csv")

ICAs_K = K["IntColAm_kgm^-1"].to_numpy()
ICAs_D = D["IntColAm_kgm^-1"].to_numpy()

diff = ICAs_K - ICAs_D
print(np.sum(diff))
print(diff)