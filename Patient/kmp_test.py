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
    parser.add_argument('--nb_samples', type=int, default=1, help='load reference trajectory !!!')       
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

    
    traj = np.loadtxt("./trajectory/trajectory_con.txt", delimiter=',')
    traj_down = downsample(traj, 16001, 200)

    # np.savetxt("./downsample_force.txt", downsample_force, fmt="%.6f", delimiter=',')

    fig_path = args.root_path + '/fig/' + control_mode 

    for i in range(5):       
        cps_obs = cps_training(
            omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,  
            nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim, dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states, 
            via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2, kh=args.kh, ref_data = traj_down
        )  

        cps_obs.preference_encoding(traj_down)          

        # t_v = force_index * args.dt    
        t_v = 150 * args.dt     
        inter_force = np.tile(np.array([1, 1, 1]), (args.nb_data, 1))      
        mu_kmp, sigma_kmp = cps_obs.trajectory_generation(param=np.array([0.15, 0.02]), t_v=t_v, F_h= inter_force)

        traj_down = mu_kmp

    cps_obs.visualization()  

    


    

