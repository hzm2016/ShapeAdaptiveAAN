import numpy as np
import argparse
from path_planning.cps_learning import *
import franka_patient
from triangle_traj import generate_triangle_uniform
from rectangle_traj import generate_rectangle_uniform


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Franka patient trajectory reproduction for triangle/rectangle task")

    # ==== general control ====
    parser.add_argument('--shape', type=str, default='triangle', choices=['triangle', 'rectangle'], help='select trajectory shape')
    parser.add_argument('--mode', type=int, default=0, help='control mode: 0-zero_force, 1-motion, 2-assistive')
    parser.add_argument('--ctl_mode', type=str, default="zero_force", help='choose control mode manually if needed')

    # ==== basic ====
    parser.add_argument('--num', type=int, default=3000)
    parser.add_argument('--iter', type=int, default=1)
    parser.add_argument('--ee_force', type=int, default=0)
    parser.add_argument('--speed', type=int, default=500)
    parser.add_argument('--delay_time', type=float, default=5.0)

    # ==== game settings ====
    parser.add_argument('--bilateral', type=int, default=0)
    parser.add_argument('--use_vr', type=int, default=0)
    parser.add_argument('--game_index', type=int, default=1)
    parser.add_argument('--motion_mode', type=int, default=0)
    parser.add_argument('--target_index', type=int, default=1)
    parser.add_argument('--target_random', type=int, default=0)

    # ==== paths ====
    parser.add_argument('--flag', type=str, default='fifth')
    parser.add_argument('--root_path', type=str, default='./data/wrist_demo')

    # ==== learning parameters ====
    parser.add_argument('--nb_data', type=int, default=200)
    parser.add_argument('--nb_samples', type=int, default=5)
    parser.add_argument('--nb_states', type=int, default=10)
    parser.add_argument('--input_dim', type=int, default=1)
    parser.add_argument('--output_dim', type=int, default=2)
    parser.add_argument('--dim', type=int, default=1)
    parser.add_argument('--Omega_dim', type=int, default=2)
    parser.add_argument('--context_dim', type=int, default=3)
    parser.add_argument('--via_num', type=int, default=5)
    parser.add_argument('--dt', type=float, default=0.01)
    parser.add_argument('--lambda_1', type=float, default=1)
    parser.add_argument('--lambda_2', type=float, default=60.0)
    parser.add_argument('--kh', type=float, default=5)

    # ==== visualization ====
    parser.add_argument('--save_fig', type=int, default=1)
    parser.add_argument('--fig_path', type=str, default='./wrist_paper')
    parser.add_argument('--folder', type=str, default='./data/wrist_demo')
    parser.add_argument('--game', type=int, default=0)

    args = parser.parse_args()

    # ==== control mode ====
    if args.mode == 0:
        control_mode = "zero_force"
    elif args.mode == 1:
        control_mode = "motion"
    elif args.mode == 2:
        control_mode = "assistive_force"
    else:
        control_mode = "zero_force"

    flag = "_bilateral_motion_demo_" + args.flag
    patient = franka_patient.FrankaPatient(300, 100, 5)

    # ==== Robot initialization ====
    home_joint_state = np.ascontiguousarray(
        [-0.0154657, -1.20477, -0.00326696, -2.04404, -0.0405798, 0.821991, 0.760124], dtype=np.float64)
    start_joint_state = np.ascontiguousarray(
        [-0.0796158, -1.03227, -0.44562, -2.50472, -0.355657, 1.55412, 0.370643], dtype=np.float64)
    speed_factor = 0.2

    start = (0.2, -0.2)
    width, height = 0.4, 0.4

    # ==== Triangle or Rectangle Task ====
    if args.shape == 'triangle':
        print("Running TRIANGLE trajectory reproduction...")
        traj_desire = np.loadtxt("./trajectory_desire/trajectory_tri.txt", delimiter=',')

        for i in range(5):
            data_list = []
            for j in range(5):
                patient.move_to_target(start_joint_state, speed_factor)
                collect = patient.zero_force(traj_desire)
                data_list.append(collect)

            data = np.vstack(data_list)
            move_data = data[:, :2]
            force_data = collect[:, 10:12]
            traj_down = resample_trajectory(move_data, 200)
            # np.savetxt(f"./triangle_reproduce/iteration{i+1}.txt", data, fmt="%.6f", delimiter=',')

            cps_obs = cps_training(
                omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,
                nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim,
                dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states,
                via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2,
                kh=args.kh, ref_data=traj_down)

            force_down = resample_trajectory(force_data, 200)
            norm = np.linalg.norm(force_down, axis=1)
            index = detect_force(force_data)
            if index is not None and len(index) > 0:
                mid_index = round(200 * index[0] / force_data.shape[0])
                F = norm[mid_index]
                a = 0.03 + 0.0003 * F
            else:
                mid_index = 100
                a = 0.05

            mid_point = traj_down[mid_index]
            mid_point[0] += a
            # np.savetxt(f"./triangle_reproduce/mid_point{i+1}.txt", mid_point, fmt="%.6f", delimiter=',')

            mu_kmp, _ = cps_obs.trajectory_generation_triangle(mid_index=mid_index, mid_point_list=[mid_point])
            # np.savetxt(f"./triangle_reproduce/reference{i+1}.txt", mu_kmp, fmt="%.6f", delimiter=',')

            traj_down = mu_kmp
            traj_num = compute_points(mu_kmp)
            traj = resample_trajectory(traj = mu_kmp, num_points= traj_num)
            # np.savetxt("./traj.txt",traj, fmt="%.6f", delimiter=',')

            traj_full = np.hstack((traj, np.full((traj.shape[0], 1), 0.55 )))

            xd, yd = generate_rectangle_uniform(start, width, height,
                                                total_points=traj.shape[0],
                                                closed=True)
            
            traj_desire = np.column_stack((xd, yd))
            traj_desire = resample_trajectory(traj = traj_desire, num_points= traj.shape[0])
            # np.savetxt("./traj_desire.txt",traj_desire, fmt="%.6f", delimiter=',')
            cps_obs.visualization()

    elif args.shape == 'rectangle':
        print("Running RECTANGLE trajectory reproduction...")
        traj_desire = np.loadtxt("./trajectory_desire/trajectory_rec.txt", delimiter=',')
        

        for i in range(4):
            data_list = []
            for j in range(5):
                patient.move_to_target(start_joint_state, speed_factor)
                collect = patient.zero_force(traj_desire)
                data_list.append(collect)

            data = np.vstack(data_list)
            move_data = data[:, :2]
            force_data = collect[:, 10:12]
            traj_down = resample_trajectory(move_data, 200)
            # np.savetxt(f"./rectangle_reproduce/iteration{i+1}.txt", data, fmt="%.6f", delimiter=',')

            cps_obs = cps_training(
                omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,
                nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim,
                dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states,
                via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2,
                kh=args.kh, ref_data=traj_down)

            force_down = resample_trajectory(force_data, 200)
            norm = np.linalg.norm(force_down, axis=1)
            index = detect_force(force_data)
            if index is not None and len(index) > 1:
                mid_index_1 = round(200 * index[0] / force_data.shape[0])
                mid_index_2 = round(200 * index[1] / force_data.shape[0])
                F = (norm[mid_index_1] + norm[mid_index_2]) / 2
                a = 0.08 + 0.003 * F
            else:
                mid_index_1, mid_index_2, a = 80, 150, 0.1

            mid_point_1 = traj_down[mid_index_1]
            mid_point_2 = traj_down[mid_index_2]
            mid_point_1[0] += a
            mid_point_2[0] += a

            # np.savetxt(f"./rectangle_reproduce/mid_point{i+1}.txt",
            #            np.vstack([mid_point_1, mid_point_2]), fmt="%.6f", delimiter=',')

            mu_kmp, _ = cps_obs.trajectory_generation_rectangle(
                mid_index_1=mid_index_1, mid_index_2=mid_index_2, mid_point_list=[mid_point_1, mid_point_2])
            # np.savetxt(f"./rectangle_reproduce/reference{i+1}.txt", mu_kmp, fmt="%.6f", delimiter=',')

            traj_down = mu_kmp
            traj_num = compute_points(mu_kmp)
            traj = resample_trajectory(traj = mu_kmp, num_points= traj_num)
            # np.savetxt("./traj.txt",traj, fmt="%.6f", delimiter=',')

            traj_full = np.hstack((traj, np.full((traj.shape[0], 1), 0.55 )))

            xd, yd = generate_rectangle_uniform(start, width, height,
                                                total_points=traj.shape[0],
                                                closed=True)
            
            traj_desire = np.column_stack((xd, yd))
            traj_desire = resample_trajectory(traj = traj_desire, num_points= traj.shape[0])
            cps_obs.visualization()

    print("Task finished successfully.")
