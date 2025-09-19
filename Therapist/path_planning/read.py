import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

def upsample_traj(mu, target_points=10001, kind="cubic"):
    """
    将轨迹插值为指定点数
    
    参数:
        mu: np.ndarray, shape = (N, D)，原始轨迹
        target_points: int, 插值后的点数
        kind: str, 插值方式 ('linear', 'cubic' 等)
    
    返回:
        mu_interp: np.ndarray, shape = (target_points, D)
    """
    n, d = mu.shape
    x_orig = np.linspace(0, 1, n)              # 原始归一化索引
    x_new = np.linspace(0, 1, target_points)   # 新索引
    mu_interp = np.zeros((target_points, d))
    for i in range(d):
        f = interp1d(x_orig, mu[:, i], kind=kind)
        mu_interp[:, i] = f(x_new)
    return mu_interp


if __name__ == "__main__":
    # ====== 读取txt轨迹文件 ======
    # 假设txt文件每行是: x y
    data = np.loadtxt("kmp.txt")   # 形状 (N, 2)
    print("原始数据形状:", data.shape)

    # ====== 插值为10001点 ======
    mu_linear = upsample_traj(data, target_points=10001, kind="linear")
    mu_cubic  = upsample_traj(data, target_points=10001, kind="cubic")
    np.savetxt("linear.txt", mu_linear)
    np.savetxt("cubic.txt", mu_cubic)

    # ====== 可视化对比 ======
    plt.figure(figsize=(6,6))
    # plt.plot(data[:,0], data[:,1], "ko--", label="原始轨迹")      # 原始
    plt.plot(mu_linear[:,0], mu_linear[:,1], "g-", alpha=0.7, label="Linear 插值")
    plt.plot(mu_cubic[:,0], mu_cubic[:,1], "b-", alpha=0.7, label="Cubic 插值")
    plt.legend()
    plt.axis("equal")
    plt.title("轨迹插值对比 (Linear vs Cubic)")
    plt.show()
