import cv2
import matplotlib.pyplot as plt
import numpy as np

bandA = cv2.imread("Data/Cotopaxi_2023-09-01T133425_fltrA_1ag_999904ss_Plume.png", -1)
bandB = cv2.imread("Data/Cotopaxi_2023-09-01T133425_fltrB_1ag_99980ss_Plume.png", -1)
flank_mask = cv2.imread("Data/Cotopaxi27Aug2023FlankMask.png", -1)

bandA_large = cv2.resize(bandA, (1296, 972), interpolation=cv2.INTER_CUBIC)
plt.imshow(bandA_large[20:890, 20:1170], cmap="gray")
plt.axis("off")
plt.savefig("C:/Users/ggp24ash/Documents/Cotopaxi_2023-09-01T133425_A.png", dpi=500, bbox_inches='tight', pad_inches=0)
plt.close()
bandB_large = cv2.resize(bandB, (1296, 972), interpolation=cv2.INTER_CUBIC)
plt.imshow(bandB_large[20:890, 20:1170], cmap="gray")
plt.axis("off")
plt.savefig("C:/Users/ggp24ash/Documents/Cotopaxi_2023-09-01T133425_B.png", dpi=500,  bbox_inches='tight', pad_inches=0)
plt.close()
#Calculate absorbance
bandB_zero = np.where(bandB == 0, 5, 0)
edge_mask = cv2.blur(bandB_zero, (11, 11))
edge_mask[:, 0:6] = 1
edge_mask[:, -5:] = 1
edge_mask[0:6, :] = 1
edge_mask[-5:, :] = 1
#shifted_flank_mask = np.concatenate([flank_mask[1:, :], np.zeros(shape=(1, flank_mask.shape[1]))], axis=0)

bandA_copy = np.ma.masked_where(edge_mask > 0, bandA)
ratio = np.ma.divide(bandA_copy.astype(np.float32), bandB.astype(np.float32))
ratio = -1 * np.ma.log(ratio)
ratio = np.ma.masked_where(edge_mask > 0, ratio)
ratio = np.where(flank_mask == 0, np.ma.min(ratio), ratio)

ratio_large = cv2.resize(ratio, (1296, 972), interpolation=cv2.INTER_CUBIC)
plt.imshow(ratio_large[20:890, 20:1170], cmap="YlGnBu_r", vmax="0.7", vmin=0)
plt.axis("off")
#plt.show()
plt.savefig("C:/Users/ggp24ash/Documents/Cotopaxi_2023-09-01T133425_Abs.png", dpi=500, bbox_inches='tight', pad_inches=0)


