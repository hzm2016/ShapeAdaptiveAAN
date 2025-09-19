import numpy as np

# ===== Parameters =====
points = 1000                # number of points
cx, cy = 0.376726, -0.0107535  # circle center
radius = 0.25
z_val = 0.482376              # fixed z value
flag_val = 0.0                # extra column
outfile = "./traj/ref_circle_simple.txt"

# Start point
start = np.array([0.126726, -0.0107535, z_val])

# Compute start angle relative to center
theta0 = np.arctan2(start[1] - cy, start[0] - cx)

# Generate circle trajectory (without endpoint)
theta = np.linspace(theta0, theta0 + 2*np.pi, points, endpoint=False)
x = cx + radius * np.cos(theta)
y = cy + radius * np.sin(theta)
z = np.full_like(x, z_val)
flag = np.full_like(x, flag_val)

# Combine into trajectory
traj = np.column_stack([x, y, z, flag])

# Append start point as the last point to close the loop
traj = np.vstack([traj, start.tolist() + [flag_val]])

# Save to txt
np.savetxt(outfile, traj, fmt="%.6f", delimiter=",")

print(f"Saved {traj.shape[0]} points to {outfile}")
print("First point:", traj[0])
print("Last point:", traj[-1])
