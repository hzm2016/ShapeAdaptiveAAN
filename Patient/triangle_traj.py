import numpy as np
import matplotlib.pyplot as plt

def generate_isosceles_triangle(start_point, base_width, height,
                                points_per_edge=100, closed=True):
    x0, y0 = start_point
    v0 = np.array([x0, y0])                            # 左上 (start)
    v1 = np.array([x0, y0 + base_width])               # 右上
    v2 = np.array([x0 + height, y0 + base_width / 2.0])# 顶点（朝下）

    if isinstance(points_per_edge, int):
        n1 = n2 = n3 = max(1, int(points_per_edge))
    else:
        n1, n2, n3 = (int(points_per_edge[0]), int(points_per_edge[1]), int(points_per_edge[2]))

    def line_points(a, b, n):
        if n <= 1:
            return np.array([a])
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
    start = (0.263322, -0.23495)
    width = 0.5
    height = 0.05

    xs, ys = generate_isosceles_triangle(start, width, height,
                                         points_per_edge=(8000, 4000, 4000),
                                         closed=True)

    # ---- 保存到 txt ----
    filename = "./trajectory/trajectory_con.txt"
    np.savetxt(filename, np.column_stack((xs, ys)), delimiter=",", fmt="%.6f")

    # ---- 可视化 ----
    plt.figure(figsize=(6, 6))
    plt.plot(xs, ys, '-o', markersize=2)
    plt.gca().set_aspect('equal', 'box')
    plt.xlabel("X (down)")
    plt.ylabel("Y (right)")
    plt.grid(True)
    plt.show()
