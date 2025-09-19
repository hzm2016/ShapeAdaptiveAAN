import tkinter as tk
import numpy as np
import zmq

# ---------------- 参数 ----------------
real_space = np.array([[-0.3, 0.3],
                       [-0.1, 0.7]])
canvas_width = 1200
canvas_height = 1200
dot_radius = 30

UPDATE_INTERVAL_MS = 20
DOWNSAMPLE = 2

# ---------------- 坐标映射 ----------------
def to_canvas_coords(x, y):
    norm_x = (x - real_space[0,0]) / (real_space[0,1]-real_space[0,0])
    norm_y = (y - real_space[1,0]) / (real_space[1,1]-real_space[1,0])
    cx = canvas_width * (norm_x)
    cy = canvas_height * (norm_y)
    return cx, cy

# ---------------- GUI 应用 ----------------
class RobotApp:
    def __init__(self, root):
        self.root = root
        self.canvas = tk.Canvas(root, width=canvas_width, height=canvas_height, bg='#2b2a2a')
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.position_label = tk.Label(root, text="Position: (0.000, 0.000)",
                                       font=('Arial', 16, 'bold'), fg='white', bg='#2b2a2a')
        self.position_label.pack(fill=tk.X)

        start_real_x = (real_space[0,0] + real_space[0,1]) / 2
        start_real_y = (real_space[1,0] + real_space[1,1]) / 2
        start_x, start_y = to_canvas_coords(start_real_x, start_real_y)

        self.robot = self.canvas.create_oval(
            start_x-dot_radius/2, start_y-dot_radius/2,
            start_x+dot_radius/2, start_y+dot_radius/2,
            fill='#4dabf7', outline='white', width=4
        )

        self.desire_robot = self.canvas.create_oval(
            start_x-dot_radius/2, start_y-dot_radius/2,
            start_x+dot_radius/2, start_y+dot_radius/2,
            fill='#ec9c34', outline='white', width=4
        )

        self.last_x, self.last_y = None, None
        self.last_dx, self.last_dy = None, None

        self.init_point = (0.263322,-0.23495)
        self.reset_threshold = 0.01

        self.points_buffer = []
        self.desire_points_buffer = []

        # self.draw_desire_path("./trajectory/triangle_trajectory.txt")
    
    def clear_trajectory(self):
        """清空轨迹线"""
        self.canvas.delete("trajectory")  # 删除所有带标签 trajectory 的线
        self.last_x, self.last_y = None, None

    def draw_desire_path(self, path_file):
        try:
            traj = np.loadtxt(path_file, delimiter=',')
            for i in range(1, traj.shape[0]):
                x1, y1 = to_canvas_coords(-traj[i-1, 1], traj[i-1, 0])
                x2, y2 = to_canvas_coords(-traj[i, 1], traj[i, 0])
                self.canvas.create_line(x1, y1, x2, y2, fill='#ec9c34', width=4)
        except Exception as e:
            print("Failed to load trajectory:", e)

    def update_robot_position(self):
        # ---------------- 实际轨迹 ----------------
        if self.points_buffer:
            buffer = self.points_buffer[::DOWNSAMPLE]
            self.points_buffer = []
            for data_point in buffer:
                x, y, reset_flag = data_point
                cx, cy = to_canvas_coords(x, y)
                self.canvas.coords(
                    self.robot,
                    cx-dot_radius/2, cy-dot_radius/2,
                    cx+dot_radius/2, cy+dot_radius/2
                )
                self.position_label.config(text=f"Position: ({x:.3f}, {y:.3f})")

                # ----------- 根据flag清空轨迹 -----------
                if reset_flag == 1:
                    self.clear_trajectory()
                    continue  # 不绘制当前线段

                # ----------- 绘制实时轨迹线 -----------
                if self.last_x is not None:
                    self.canvas.create_line(
                        self.last_x, self.last_y, cx, cy,
                        fill='#5ec2ff', width=6, tags="trajectory"
                    )
                self.last_x, self.last_y = cx, cy

        # ---------------- Desire轨迹 ----------------
        if self.desire_points_buffer:
            buffer = self.desire_points_buffer[::DOWNSAMPLE]
            self.desire_points_buffer = []
            for dx, dy in buffer:
                dcx, dcy = to_canvas_coords(dx, dy)
                self.canvas.coords(
                    self.desire_robot,
                    dcx-dot_radius/2, dcy-dot_radius/2,
                    dcx+dot_radius/2, dcy+dot_radius/2
                )
                if self.last_dx is not None:
                    self.canvas.create_line(self.last_dx, self.last_dy, dcx, dcy, fill='#ec9c34', width=6)
                self.last_dx, self.last_dy = dcx, dcy

# ---------------- ZMQ 接收 ----------------
def receive_data():
    while True:
        try:
            msg = socket.recv(flags=zmq.NOBLOCK)
            data = np.frombuffer(msg, dtype=np.float64)
            if data.size >= 5:
                app.points_buffer.append((data[1], data[0], int(data[4])))
                app.desire_points_buffer.append((data[3], data[2]))
        except zmq.Again:
            break
    root.after(UPDATE_INTERVAL_MS, update_loop)

def update_loop():
    app.update_robot_position()
    receive_data()

# ---------------- 主程序 ----------------
if __name__ == "__main__":
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect("tcp://10.157.174.209:6001")  # 替换发送端IP
    socket.RCVHWM = 1000

    root = tk.Tk()
    root.title("Real-time Robot Trajectory (Actual + Desire)")
    app = RobotApp(root)

    root.after(UPDATE_INTERVAL_MS, update_loop)
    root.mainloop()
