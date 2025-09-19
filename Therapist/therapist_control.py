import numpy as np 
from path_planning.cps_learning import *
import franka_therapist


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

    therapist = franka_therapist.FrankaTherapist(300, 100, 5)

    home_joint_state = np.ascontiguousarray([-0.0154657,-1.20477,-0.00326696,-2.04404,-0.0405798,0.821991,0.760124], dtype=np.float64)
    # start_joint_state = np.ascontiguousarray([0, -3.1415/4, 0, -3 * 3.1415/4, 0, 3.1415/2, 3.1415/4], dtype=np.float64)
    start_joint_state = np.ascontiguousarray([0.0214362,-0.787464,-0.516277,-2.30206,-0.342168,1.6003,0.365886], dtype=np.float64) # ee_pos = 0.263322,-0.23495,0.573791
    speed_factor = 0.2
    traj_desire = np.loadtxt("./trajectory/rectangle_trajectory.txt", delimiter=',')

    Data_list = []

    move_to_start = therapist.move_to_target(start_joint_state ,speed_factor)

    follow = therapist.move_follow(800,50,traj_desire)

    move_to_home = therapist.move_to_target(home_joint_state ,speed_factor)


    

