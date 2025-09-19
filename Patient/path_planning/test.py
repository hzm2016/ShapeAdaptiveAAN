import numpy as np

traj_after = np.loadtxt("path_planning/ref_full.txt", delimiter=',')
print(np.isnan(traj_after).any())  # True 表示有 NaN
print(np.isinf(traj_after).any())  # True 表示有 Inf
