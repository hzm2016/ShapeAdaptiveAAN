import numpy as np 
from path_planning.cps_learning import *
import franka_patient


if __name__ == "__main__":   
    parser = argparse.ArgumentParser()     

    parser.add_argument('--mode', type=int, default=0, help='choose mode first !!!!')       
    parser.add_argument('--ctl_mode', type=str, default="zero_force", help='choose mode first !!!!')       
    
    # //// basics ///////////  
    parser.add_argument('--num', type=int, default=3000, help='choose index first !!!!')       
    parser.add_argument('--iter', type=int, default=1, help='choose index first !!!!')       
    parser.add_argument('--ee_force', type=int, default=0, help='select from {1, 2, 3}')       
    parser.add_argument('--speed', type=int, default=500, help='select from {1, 2, 3}')      
    parser.add_argument('--delay_time', type=float, default=5.0, help='select from {1, 2, 3}')   

    # //// path /////////////
    parser.add_argument('--flag', type=str, default='fifth', help='choose index first !!!!')      
    parser.add_argument('--file_name', type=str, default='x_p', help='load reference trajectory !!!')       
    parser.add_argument('--root_path', type=str, default='./data/wrist_demo', help='choose index first !!!!')    

    # //// learning /////////
    parser.add_argument('--nb_data', type=int, default=200, help='choose index first !!!!')      
    parser.add_argument('--nb_samples', type=int, default=3, help='load reference trajectory !!!')       
    parser.add_argument('--nb_states', type=int, default=10, help='choose index first !!!!')      
    parser.add_argument('--data_name', type=str, default='', help='choose index first !!!!')      
    parser.add_argument('--sample_num', type=int, default=5000, help='choose index first !!!!')      
    parser.add_argument('--input_dim', type=int, default=1, help='choose index first !!!!')      
    parser.add_argument('--output_dim', type=int, default=2, help='load reference trajectory !!!')     
    parser.add_argument('--dim', type=int, default=1, help='via num !!!')     
    parser.add_argument('--Omega_dim', type=int, default=2, help='via num !!!')    
    parser.add_argument('--context_dim', type=int, default=3, help='via num !!!')    
    parser.add_argument('--via_num', type=int, default=3, help='via num !!!')     
    parser.add_argument('--dt', type=float, default=0.01, help='choose mode first !!!!')       
    parser.add_argument('--lambda_1', type=float, default=1.0, help='lambda_1 !!!')    
    parser.add_argument('--lambda_2', type=float, default=20.0, help='lambda_2 !!!')    
    parser.add_argument('--kh', type=float, default=20.0, help='lambda_2 !!!')    

    parser.add_argument('--save_fig', type=int, default=1, help='choose index first !!!!')     
    parser.add_argument('--fig_path', type=str, default='./wrist_paper', help='choose index first !!!!')    
    parser.add_argument('--font_name', type=str, default='G', help='choose index first !!!!')  
    parser.add_argument('--folder', type=str, default='./data/wrist_demo', help='choose index first !!!!')      
	# parser.add_argument('--mode_flag', type=str, default='./data/wrist_demo', help='choose index first !!!!')       
    parser.add_argument('--game', type=int, default=0, help='choose mode first !!!!')    

    args = parser.parse_args()     

    if args.mode==0:   
        control_mode = "zero_force"    
    elif args.mode==1:    
        control_mode = "motion"  
    elif args.mode==2:    
        control_mode= "assistive_force"    
    else:   
        control_mode = "zero_force"    

    flag = "_baletral_motion_demo_" + args.flag

    patient = franka_patient.FrankaPatient(300, 100, 5)

    home_joint_state = np.ascontiguousarray([-0.0154657,-1.20477,-0.00326696,-2.04404,-0.0405798,0.821991,0.760124], dtype=np.float64)
    # start_joint_state = np.ascontiguousarray([0, -3.1415/4, 0, -3 * 3.1415/4, 0, 3.1415/2, 3.1415/4], dtype=np.float64)
    start_joint_state = np.ascontiguousarray([0.0214362,-0.787464,-0.516277,-2.30206,-0.342168,1.6003,0.365886], dtype=np.float64) # ee_pos = 0.263322,-0.23495,0.573791
    speed_factor = 0.2
    traj_path = './trajectory/trajectory_rec_ref.txt'
    traj = np.loadtxt(traj_path, delimiter=',') 
    traj_desire = np.loadtxt("./trajectory/rectangle_trajectory.txt", delimiter=',')
    traj_full = np.hstack((traj, np.full((traj.shape[0], 1), 0.573791 )))
    traj_down = downsample(traj, 24001, 200)
    # np.savetxt("./traj_ref.txt",traj_down, fmt="%.6f", delimiter=',')
    
    for i in range(3):
        data_list = []

        for j in range(4):
            move_to_start = patient.move_to_target(start_joint_state ,speed_factor)
            collect = patient.move_collect(traj_full)
            data_list.append(collect)
        

        data = np.vstack(data_list)
        move_data = data[:, :2]
        np.savetxt("./move_traj_2.txt",move_data, fmt="%.6f", delimiter=',')
        force_data = data[3203:, 3:5]

        force_norm = np.linalg.norm(force_data, axis=1)
        idxmax = np.argmax(force_norm)

        downsample_data = downsample(move_data, 72003, 600)
        np.savetxt("./downsample_2.txt",downsample_data, fmt="%.6f", delimiter=',')
        downsample_force = downsample(force_data, 16001, 200)

        # np.savetxt("./downsample_force.txt", downsample_force, fmt="%.6f", delimiter=',')

        fig_path = args.root_path + '/fig/' + control_mode        

        cps_obs = cps_training(
            omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,  
            nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim, dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states, 
            via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2, kh=args.kh, ref_data = traj_down
        )  

        mu_gmr, sigma_gmr = cps_obs.preference_encoding(downsample_data)          

    
        force_index = int(round(idxmax / (len(move_data) - 1) * (args.nb_data - 1)))
        # t_v = force_index * args.dt    
        t_v = 133 * args.dt     
        inter_force = np.tile(np.array([1, 1, 1]), (args.nb_data, 1))      
        mu_kmp, sigma_kmp = cps_obs.trajectory_generation( param=np.array([0.33, 0.02]), t_v=t_v, F_h= inter_force) 
        # # np.savetxt("path_planning/ref_data.txt", mu_kmp, fmt="%.6f", delimiter=',')
        traj_down = mu_kmp      
        traj = upsample(mu = mu_kmp,target_points=16001)
        traj_full = np.hstack((traj, np.full((traj.shape[0], 1), 0.573791 )))
        # np.savetxt("./trajectory_up.txt", traj_full, fmt="%.6f", delimiter=',')
        cps_obs.visualization()  

    move_to_home =patient.move_to_target(home_joint_state ,speed_factor)

    


    

