import tkinter as tk
import numpy as np
import zmq
import math

real_space = np.array([[-0.25, 0.25],
                       [0.18, 0.68]])
canvas_width = 2000
canvas_height = 1000
dot_radius = 40

UPDATE_INTERVAL_MS = 20
DOWNSAMPLE = 2
force_threshold = 8.0
iteration_list = [1, 3, 6, 9]

def to_canvas_coords(x, y):
    norm_x = (x - real_space[0,0]) / (real_space[0,1]-real_space[0,0])
    norm_y = (y - real_space[1,0]) / (real_space[1,1]-real_space[1,0])
    cx = canvas_width * (norm_x)
    cy = canvas_height * (norm_y)
    return cx, cy

class RobotApp:
    def __init__(self, root):
        self.root = root
        self.canvas = tk.Canvas(root, width=canvas_width, height=canvas_height, bg="#FFFFFF")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # 显示 Iteration / Episode
        self.counter_label = tk.Label(root, text="Iteration: 0 | Episode: 0",
                                      font=('Times New Roman', 50, 'bold'), fg='black', bg="#FFFFFF")
        self.counter_label.pack(fill=tk.X)

        start_real_x = (real_space[0,0] + real_space[0,1]) / 2
        start_real_y = (real_space[1,0] + real_space[1,1]) / 2
        start_x, start_y = to_canvas_coords(start_real_x, start_real_y)

        self.robot = self.canvas.create_oval(
            start_x-dot_radius/2, start_y-dot_radius/2,
            start_x+dot_radius/2, start_y+dot_radius/2,
            fill='#4dabf7', outline='black', width=10
        )

        self.desire_robot = self.canvas.create_oval(
            start_x-dot_radius/2, start_y-dot_radius/2,
            start_x+dot_radius/2, start_y+dot_radius/2,
            fill='#ec9c34', outline='black', width=10
        )

        self.last_x, self.last_y = None, None
        self.last_dx, self.last_dy = None, None

        self.init_point = (0.263322,-0.23495)
        self.reset_threshold = 0.01

        self.points_buffer = []
        self.desire_points_buffer = []

        self.iteration = 1
        self.episode = 0
        self.i = 0
        self.prev_clear = 0 

        self.force_active = False

    def clear_trajectory(self):
        self.canvas.delete("trajectory")
        self.last_x, self.last_y = None, None
        if self.episode < 5:
            self.episode += 1
        else:
            self.i += 1
            self.episode = 1
            self.iteration = iteration_list[self.i]
        self.counter_label.config(text=f"Iteration: {self.iteration} | Episode: {self.episode}")

    def draw_force_arrow(self, cx, cy, fx, fy):
        norm = math.sqrt(fx**2 + fy**2)
        if norm < 1e-6:
            return
        scale = 200 / norm
        dy, dx = -fx * scale, -fy * scale
        if not self.force_active:
            arrow_id = self.canvas.create_line(cx, cy, cx+dx, cy+dy,
                                               arrow=tk.LAST, fill="#b63a3a", width=20, tags="force_arrow")
            self.root.after(3000, lambda: self.canvas.delete(arrow_id))
            self.force_active = True

    def update_robot_position(self):
        if self.points_buffer:
            buffer = self.points_buffer[::DOWNSAMPLE]
            self.points_buffer = []
            for data_point in buffer:
                if len(data_point) == 2:
                    x, y = data_point
                    fx, fy = 0.0, 0.0
                else:
                    x, y, fx, fy = data_point

                cx, cy = to_canvas_coords(x, y)
                self.canvas.coords(
                    self.robot,
                    cx-dot_radius/2, cy-dot_radius/2,
                    cx+dot_radius/2, cy+dot_radius/2
                )
                if x == 0 and y == 0:
                    if self.prev_clear == 0:
                        self.clear_trajectory()
                    self.prev_clear = 1
                    self.force_active = False
                    continue
                else:
                    self.prev_clear = 0

                if self.last_x is not None:
                    self.canvas.create_line(
                        self.last_x, self.last_y, cx, cy,
                        fill='#5ec2ff', width=20, tags="trajectory"
                    )
                self.last_x, self.last_y = cx, cy

                if math.sqrt(fx**2 + fy**2) > force_threshold:
                    self.draw_force_arrow(cx, cy, fx, fy)
                else:
                    self.force_active = False


            self.canvas.tag_raise(self.robot)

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
                    self.canvas.create_line(self.last_dx, self.last_dy, dcx, dcy, fill='#ec9c34', width=20)
                self.last_dx, self.last_dy = dcx, dcy
            self.canvas.tag_raise(self.desire_robot)

def receive_data():
    while True:
        try:
            msg = socket.recv(flags=zmq.NOBLOCK)
            data = np.frombuffer(msg, dtype=np.float64)
            if data.size >= 5:
                app.points_buffer.append((data[1], data[0], data[5], data[6]))
                app.desire_points_buffer.append((data[3], data[2]))
        except zmq.Again:
            break
    root.after(UPDATE_INTERVAL_MS, update_loop)

def update_loop():
    app.update_robot_position()
    receive_data()

if __name__ == "__main__":
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.connect("tcp://10.157.174.209:6002")
    socket.RCVHWM = 1000

    root = tk.Tk()
    root.title("Real-time Robot Trajectory")
    app = RobotApp(root)

    root.after(UPDATE_INTERVAL_MS, update_loop)
    root.mainloop()
