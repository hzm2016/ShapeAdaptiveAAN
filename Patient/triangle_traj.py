import numpy as np
import matplotlib.pyplot as plt

def generate_isosceles_triangle(start_point, base_width, height,
                                points_per_meter=1000, closed=True):
    x0, y0 = start_point
    v0 = np.array([x0, y0])                            
    v1 = np.array([x0, y0 + base_width])               
    v2 = np.array([x0 + height, y0 + base_width / 2.0])

    def edge_len(a, b):
        return np.linalg.norm(b - a)

    len1 = edge_len(v0, v1)
    len2 = edge_len(v1, v2)
    len3 = edge_len(v2, v0)
    perimeter = len1 + len2 + len3

    n1 = max(2, int(len1 * points_per_meter))
    n2 = max(2, int(len2 * points_per_meter))
    n3 = max(2, int(len3 * points_per_meter))

    def line_points(a, b, n):
        return np.vstack([
            np.linspace(a[0], b[0], n, endpoint=False),
            np.linspace(a[1], b[1], n, endpoint=False)
        ]).T

    pts1 = line_points(v0, v1, 8000)
    pts2 = line_points(v1, v2, 8944)
    pts3 = line_points(v2, v0, 8944)

    pts = np.vstack([pts1, pts2, pts3])

    if closed:
        pts = np.vstack([pts, v0])

    return pts[:, 0], pts[:, 1]


def generate_triangle_uniform(start_point, base_width, height, total_points=1000, closed=True):
    x0, y0 = start_point
    v0 = np.array([x0, y0])                           
    v1 = np.array([x0, y0 + base_width])               
    v2 = np.array([x0 + height, y0 + base_width / 2]) 

    def edge_len(a, b):
        return np.linalg.norm(b - a)

    len1 = edge_len(v0, v1)
    len2 = edge_len(v1, v2)
    len3 = edge_len(v2, v0)
    perimeter = len1 + len2 + len3

    n1 = max(2, int(total_points * len1 / perimeter))
    n2 = max(2, int(total_points * len2 / perimeter))
    n3 = max(2, total_points - n1 - n2) 

    def line_points(a, b, n):
        return np.vstack([
            np.linspace(a[0], b[0], n, endpoint=False),
            np.linspace(a[1], b[1], n, endpoint=False)
        ]).T

    pts1 = line_points(v0, v1, n1)
    pts2 = line_points(v1, v2, n2)
    pts3 = line_points(v2, v0, n3)

    pts = np.vstack([pts1, pts2, pts3])
    if closed:
        pts = np.vstack([pts, v0])

    return pts[:, 0], pts[:, 1]


if __name__ == "__main__":
    start = (0.2, -0.2)
    width = 0.4
    height = 0.4
    density = 20000  

    points = np.loadtxt("./traj.txt", delimiter=",")
    num = points.shape[0]

    xs, ys = generate_triangle_uniform(start, width, height,
                                         total_points=num,
                                         closed=True)

    filename = "./triangle.txt"
    np.savetxt(filename, np.column_stack((xs, ys)), delimiter=",", fmt="%.6f")

    plt.figure(figsize=(6, 6))
    plt.plot(xs, ys, '-o', markersize=2)
    plt.gca().set_aspect('equal', 'box')
    plt.xlabel("X (down)")
    plt.ylabel("Y (right)")
    plt.grid(True)
    plt.show()
