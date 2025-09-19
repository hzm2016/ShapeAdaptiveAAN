import numpy as np
import matplotlib.pyplot as plt 
# traj_after = np.loadtxt("path_planning/ref_full.txt", delimiter=',')
# print(np.isnan(traj_after).any())  # True 表示有 NaN
# print(np.isinf(traj_after).any())  # True 表示有 Inf
from cps_learning_main import * 

# if __name__ == "__main__":  
    # # path_pattern    = 'triangle' 
    # path_pattern  = 'rectangle'   
    
    # iteration_index = 0 
    # distance_list   = [0.3, 0.4, 0.5, 0.6]
    
    # # real_path = np.loadtxt("../data/data_" + path_pattern + "/downsample_2.txt", delimiter=',', skiprows=0)  
    # # print("data path :", real_path.shape)   
    # # path_ref  = np.loadtxt("../data/data_" + path_pattern + "/traj_ref.txt", delimiter=',', skiprows=0)  
    # # print("data path :", path_ref.shape)   
    
    # real_path = np.loadtxt("../data/data_" + path_pattern + "/MovingData_" + str(distance_list[iteration_index]) + ".txt", delimiter=',', skiprows=0)  
    # print("data path :", real_path.shape)   
    # path_ref  = np.loadtxt("../data/data_" + path_pattern + "/reference_" + str(distance_list[iteration_index]) + ".txt", delimiter=',', skiprows=0)  
    # print("data path :", path_ref.shape)  
    # # force_path = np.loadtxt("../data/data_force/data_" + path_pattern + "/force_" + str(distance_list[iteration_index]) + ".txt", delimiter=',', skiprows=0)[::10, :]  
    
    # num_old_waypoints = path_ref.shape[0]  
    # num_new_waypoints = 5 * num_old_waypoints  
    # t_list_old = np.linspace(0, 1, num_old_waypoints)  
    # t_list_new = np.linspace(0, 1, num_new_waypoints)  
    
    # real_path_resampled = np.zeros((num_new_waypoints, 2))
    # real_path_resampled[:, 0] = np.interp(t_list_new, t_list_old, real_path[:, 0])  
    # real_path_resampled[:, 1] = np.interp(t_list_new, t_list_old, real_path[:, 1])  
    # np.savetxt("../data/data_" + path_pattern + "/downsample_five_" + str(iteration_index) +  ".txt", real_path_resampled, delimiter=',')  
    
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from cps_learning_main import spectral_arc_length 


def path_length(waypoints):  
    waypoints = np.array(waypoints)
    diffs = np.diff(waypoints, axis=0)  
    dists = np.linalg.norm(diffs, axis=1)  
    return np.sum(dists)


def pls_sklearn_fit_predict(X, Y, n_components=2, scale=True):
    """
    使用 scikit-learn 的 PLSRegression 拟合并预测。
    Parameters
    ----------
    X : (n_samples, n_features) array
    Y : (n_samples,) 或 (n_samples, n_targets) array
    n_components : 提取的潜在成分数
    scale : 是否标准化 X、Y
    
    Returns
    -------
    model : 拟合好的 PLSRegression 对象
    Y_pred : (n_samples, n_targets) 训练集上的预测
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]

    if scale:
        xscaler = StandardScaler().fit(X)
        yscaler = StandardScaler().fit(Y)
        Xs = xscaler.transform(X)
        Ys = yscaler.transform(Y)
        model = PLSRegression(n_components=n_components, scale=False)
        model.fit(Xs, Ys)
        Y_pred = yscaler.inverse_transform(model.predict(Xs))
        # 将 scaler 附在 model 上，便于外部调用
        model.xscaler_, model.yscaler_ = xscaler, yscaler
    else:
        model = PLSRegression(n_components=n_components, scale=False)
        model.fit(X, Y)
        Y_pred = model.predict(X)
        model.xscaler_ = model.yscaler_ = None
    return model, Y_pred


def generate_data(
    args=None,
    path_pattern='triangle'  
):  
    path_ref     = np.loadtxt("../data/data_" + path_pattern + "/reference_0.6.txt", delimiter=',', skiprows=0)  
    print("path_ref :", path_ref.shape)  
    mu_traj_list = []  
     
    via_points_list = [] 
    for iteration_index in range(10):   
        real_path = np.loadtxt("../data/" + path_pattern + "_kmp/iteration" + str(iteration_index) + ".txt", delimiter=',', skiprows=0)  
        print("data path :", real_path.shape)   
        idx = np.linspace(0, real_path.shape[0]-1, 1000, dtype=int)  
        # print("idx :", idx)    
        downsampled_path_patient = real_path[idx][:, :2]   

        cps_obs = cps_training(
            omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,  
            nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim, dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states, 
            via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2, kh=args.kh
        )   
        cps_obs.preference_encoding(downsampled_path_patient)   
        fig_name = path_pattern + '_' + str(iteration_index)    
        
        # plot_via_points(
        #     ref_data=path_ref,       
        #     real_data=downsampled_path_patient,    
        #     nb_via_points=None,           
        #     via_points=None,     
        #     via_index_list=None,        
        #     nb_samples=args.nb_samples,    
        #     mu_gmr=cps_obs.mu_gmr_plot,    
        #     mu_kmp=None,       
        #     sigma_gmr=cps_obs.sigma_gmr_plot,         
        #     sigma_kmp=None,         
        #     gmr_model=cps_obs.gmr_model,     
        #     Y_obs=None,   
        #     mu_posterior=None,   
        #     mu_gp_rshp=None,    
        #     sigma_gp_rshp=None,    
        #     obs_center=None,     
        #     obs_r=None,     
        #     start=None,  
        #     end=None,   
        #     x_lim=[0.1, 0.7],   
        #     y_lim=[-0.3, 0.3],   
        #     x_label='Y[m]', 
        #     y_label='X[m]',   
        #     save_fig=True,    
        #     fig_path='../data/figures', 
        #     fig_name=fig_name      
        # )   

        mu_traj_list.append((cps_obs.mu_gmr_plot - path_ref).reshape(-1, 1))      
        
    print("input :", np.squeeze(np.array(mu_traj_list)).shape)    


def reproduce_traj(
    args        =None,
    path_pattern='triangle',
    via_num     = 5     
): 
    path_ref     = np.loadtxt("../data/data_" + path_pattern + "/reference_0.6.txt", delimiter=',', skiprows=0)  
    print("path_ref :", path_ref.shape)  
    
    cps_obs = cps_training(
        omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,  
        nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim, dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states, 
        via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2, kh=args.kh
    )   
    mu_traj_list    = []   
    
    via_time_list   = []  
    via_points_list = []  
    via_var_list    = []   
    via_index_list  = []  
    tri_via_points  = [[0.3, 0], [0.4, 0.0], [0.5, 0.0], [0.6, 0.0]]
    rec_via_points  = [[[0.3, 0.22], [0.3, -0.2]], [[0.4, 0.2], [0.4, -0.2]], [[0.5, 0.2],[0.5, -0.2]], [[0.6, 0.2], [0.6, -0.2]]] 
    
    via_points = np.zeros((via_num, 2))     
    
    via_var = []   
    for index in range(via_num):       
        via_var_single = 5E-6 * np.eye(cps_obs.output_dim)      
        via_var.append(via_var_single)   
    via_var[0] = 1E-6 * np.eye(cps_obs.output_dim)  
    via_var[-1] = 1E-6 * np.eye(cps_obs.output_dim)  
    via_var[3] = 1E-6 * np.eye(cps_obs.output_dim)  
    via_var[2] = 5E-6 * np.eye(cps_obs.output_dim)  
    
    for iteration_index in range(1):   
        real_path = np.loadtxt("../data/" + path_pattern + "_kmp_2/iteration" + str(iteration_index) + ".txt", delimiter=',', skiprows=0)  
        print("data path :", real_path.shape)   
        idx = np.linspace(0, real_path.shape[0]-1, 1000, dtype=int)  
        downsampled_path_patient = real_path[idx][:, :2]   
        
        cps_obs.preference_encoding(downsampled_path_patient)   
        fig_name = path_pattern + '_2_' + str(iteration_index)    
        
        ####################### kmp #######################
        print("path_length :", path_length(cps_obs.mu_gmr))
        total_length = path_length(cps_obs.mu_gmr)
        first_index  = round(0.4/total_length*cps_obs.nb_data)  
        
        # four via num 
        if via_num == 4: 
            mid_index    = round(((path_length(cps_obs.mu_gmr) - 0.4)/2 +0.4)/total_length*cps_obs.nb_data)
            print("second_index :", mid_index)  
            via_index    = [0, first_index, mid_index, 199] 
            via_time     = np.array(via_index)/cps_obs.nb_data * cps_obs.T  
            via_points[2, :] = tri_via_points[iteration_index]  
            via_points[0, :] = [0.2, -0.2]   
            via_points[1, :] = [0.2, 0.2]
            via_points[3, :] = [0.2, -0.2]    
        
        # five via num 
        if via_num == 5:  
            second_index = 100  
            third_index  = second_index + first_index  
            via_index    = [0, first_index, second_index, third_index, 199]   
            via_time     = np.array(via_index)/cps_obs.nb_data * cps_obs.T  
            via_points[2, :] = rec_via_points[iteration_index][0]   
            via_points[3, :] = rec_via_points[iteration_index][1]    
            via_points[0, :] = [0.2, -0.2]   
            via_points[1, :] = [0.2, 0.2]
            via_points[-1, :] = [0.2, -0.2] 
            
        if via_num == 6:  
            second_index = 100  
            third_index  = second_index + first_index  
            mid_index    = (second_index + third_index)//2  
            via_index    = [0, first_index, second_index, mid_index, third_index, 199]   
            via_time     = np.array(via_index)/cps_obs.nb_data * cps_obs.T  
            via_points[2, :] = rec_via_points[iteration_index][0]   
            via_points[3, :] = (np.array(rec_via_points[iteration_index][0])+ np.array(rec_via_points[iteration_index][1]))/2 
            via_points[4, :] = rec_via_points[iteration_index][1]    
            via_points[0, :] = [0.2, -0.2]   
            via_points[1, :] = [0.2, 0.22]
            via_points[-1, :] = [0.2, -0.2]     
        
        cps_obs.generate_trajectory_from_obs(
            via_time=via_time, 
            via_points=via_points, 
            via_var_list=via_var, 
            via_index_list=via_index
        )   
        ####################### kmp #######################
        
        plot_via_points(
            ref_data=path_ref,       
            real_data=downsampled_path_patient,    
            nb_via_points=via_num,           
            via_points=via_points,     
            via_index_list=via_index,         
            nb_samples=args.nb_samples,    
            mu_gmr=cps_obs.mu_gmr_plot,    
            mu_kmp=cps_obs.mu_kmp,        
            sigma_gmr=cps_obs.sigma_gmr_plot,         
            sigma_kmp=cps_obs.sigma_kmp,          
            gmr_model=cps_obs.gmr_model,     
            Y_obs=None,   
            mu_posterior=None,   
            mu_gp_rshp=None,    
            sigma_gp_rshp=None,    
            obs_center=None,     
            obs_r=None,     
            start=None,  
            end=None,   
            x_lim=[0.1, 0.7],   
            y_lim=[-0.3, 0.3],   
            x_label='Y[m]', 
            y_label='X[m]',   
            save_fig=True,    
            fig_path='../data/figures', 
            fig_name=fig_name      
        )   

    #     mu_traj_list.append((cps_obs.mu_gmr_plot - path_ref).reshape(-1, 1))      
        
    # print("input :", np.squeeze(np.array(mu_traj_list)).shape)    

    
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

    # //// game /////////////   
    parser.add_argument('--bilateral', type=int, default=0, help='choose mode first !!!!')       
    parser.add_argument('--use_vr', type=int, default=0, help='choose mode first !!!!')       
    parser.add_argument('--game_index', type=int, default=1, help='select from {1, 2, 3}')        
    parser.add_argument('--motion_mode', type=int, default=0, help='select from {1, 2, 3}')        
    parser.add_argument('--target_index', type=int, default=1, help='select from {0, ..., 7}')        
    parser.add_argument('--target_random', type=int, default=0, help='select from {0, 1}')      
 
    # //// path /////////////  
    parser.add_argument('--flag', type=str, default='fifth', help='choose index first !!!!')      
    parser.add_argument('--file_name', type=str, default='x_p', help='load reference trajectory !!!')       
    parser.add_argument('--root_path', type=str, default='./data/wrist_demo', help='choose index first !!!!')    

    # //// learning /////////  
    parser.add_argument('--nb_data', type=int, default=200, help='choose index first !!!!')      
    parser.add_argument('--nb_samples', type=int, default=5, help='load reference trajectory !!!')       
    parser.add_argument('--nb_states', type=int, default=10, help='choose index first !!!!')      
    parser.add_argument('--data_name', type=str, default='', help='choose index first !!!!')      
    parser.add_argument('--sample_num', type=int, default=5000, help='choose index first !!!!')      
    parser.add_argument('--input_dim', type=int, default=1, help='choose index first !!!!')      
    parser.add_argument('--output_dim', type=int, default=2, help='load reference trajectory !!!')      
    parser.add_argument('--dim', type=int, default=1, help='via num !!!')     
    parser.add_argument('--Omega_dim', type=int, default=2, help='via num !!!')      
    parser.add_argument('--context_dim', type=int, default=3, help='via num !!!')      
    parser.add_argument('--via_num', type=int, default=5, help='via num !!!')      
    parser.add_argument('--dt', type=float, default=0.01, help='choose mode first !!!!')     
      
    parser.add_argument('--lambda_1', type=float, default=1.0, help='lambda_1 !!!')    
    parser.add_argument('--lambda_2', type=float, default=60.0, help='lambda_2 !!!')    
    parser.add_argument('--kh', type=float, default=2., help='kh !!!')    
    
    # parser.add_argument('--lambda_1', type=float, default=1, help='lambda_1 !!!')    
    # parser.add_argument('--lambda_2', type=float, default=60.0, help='lambda_2 !!!')    
    # parser.add_argument('--kh', type=float, default=2.5, help='kh !!!')   
    
    # parser.add_argument('--lambda_1', type=float, default=5, help='lambda_1 !!!')    
    # parser.add_argument('--lambda_2', type=float, default=10.0, help='lambda_2 !!!')    
    # parser.add_argument('--kh', type=float, default=0.7, help='kh !!!')   # 1.5 

    parser.add_argument('--save_fig', type=int, default=1, help='choose index first !!!!')     
    parser.add_argument('--fig_path', type=str, default='./wrist_paper', help='choose index first !!!!')    
    parser.add_argument('--font_name', type=str, default='G', help='choose index first !!!!')  
    parser.add_argument('--folder', type=str, default='./data/wrist_demo', help='choose index first !!!!')      
	# parser.add_argument('--mode_flag', type=str, default='./data/wrist_demo', help='choose index first !!!!')       
    parser.add_argument('--game', type=int, default=0, help='choose mode first !!!!')    

    args = parser.parse_args()     

    ################################################# 
    # generate_data(
    #     args=args, 
    #     path_pattern='triangle'  
    # )  
    
    reproduce_traj(
        args        =args, 
        path_pattern='rectangle',
        via_num     = 6    
    )   
    
    # input_state     = []  
    # Y     = [] 
    # via_points_list = [[0.35, 0.0164], [0.45, 0.0164], [0.55, 0.0164], [0.65, 0.0164]] 
    # for iteration_index in range(4): 
    #     real_path = np.loadtxt("../data/data_" + path_pattern + "/downsample_five_" + str(iteration_index) + ".txt", delimiter=',', skiprows=0)  
    #     print("data path :", real_path.shape)   
    #     path_ref  = np.loadtxt("../data/data_" + path_pattern + "/reference_" + str(distance_list[iteration_index]) + ".txt", delimiter=',', skiprows=0)  
    #     print("data path :", path_ref.shape)   
    #     # path_ref  = np.loadtxt("../data/data_" + path_pattern + "/reference_" + str(distance_list[3]) + ".txt", delimiter=',', skiprows=0)  
    #     # print("data path :", path_ref.shape)  

    #     cps_obs = cps_training(
    #         omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,  
    #         nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim, dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states, 
    #         via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2, kh=args.kh
    #     )   
    #     cps_obs.preference_encoding(real_path)    
        
    #     input_state.append(np.reshape(cps_obs.mu_gmr - path_ref, (-1))) 
    #     Y.append(via_points_list[iteration_index])  
    
    # model, Yhat = pls_sklearn_fit_predict(np.array(input_state), np.array(Y), n_components=10, scale=True) 
    
    # print(Yhat) 
    # print("Train R^2:", 1 - np.sum((Yhat.ravel()-Y)**2)/np.sum((Y-np.mean(Y))**2))
    
    
    # fig, axs = plt.subplots(1, 1, figsize=(12, 5))    
    # plt.plot(Y, label='Y', linewidth=5, color='black')   
    # plt.plot(Yhat, label='Yhat', color='gray', linewidth=2)    
    # print(np.array(input_state).shape)    
    
    # real_path = real_path * 100 - np.array([20.0, 0.0])  
    #################################################  
    
    
    # rng = np.random.default_rng(0)
    # X = rng.normal(size=(100, 10))
    # # 构造一个与前两主方向相关的 Y
    # Y = 2*X[:, 0] - 1.5*X[:, 1] + 0.3*rng.normal(size=100)  
    # model, Yhat = pls_sklearn_fit_predict(X, Y, n_components=2, scale=True)
    # print("Train R^2:", 1 - np.sum((Yhat.ravel()-Y)**2)/np.sum((Y-np.mean(Y))**2))  
    # fig, axs = plt.subplots(1, 1, figsize=(12, 5))    
    # plt.plot(Y, label='Y', linewidth=5, color='black')   
    # plt.plot(Yhat, label='Yhat', color='gray', linewidth=2)    
    # plt.show()   
    
    ###############################################
    # distance_list   = [0.3, 0.4, 0.5, 0.6]  
    # index = 2 
    # real_path = np.loadtxt("../data/Baseline1 3/bind"+ str(index) +"-2.txt", delimiter=',', skiprows=0)  
    # print("data path :", real_path.shape)   
    # ###############################################
    # path_pattern = 'triangle'  
    # # # path_pattern = 'rectangle'    
    # iteration_index = 3   
    
    # # distance_list   = [0.3, 0.4, 0.5, 0.6]  
    # real_path = np.loadtxt("../data/" + path_pattern + "_kmp/iteration" + str(iteration_index) + ".txt", delimiter=',', skiprows=0)  
    # print("data path :", real_path.shape)   
    # idx = np.linspace(0, real_path.shape[0]-1, 1000, dtype=int)  
    # print("idx :", idx)   
    # downsampled_real_pos = real_path[idx][:, :2]  
    # # print("real_pos :", real_pos.shape)  
    # # downsampled_real_pos = real_pos[idx]   
    # ref_path = np.loadtxt("../data/data_" + path_pattern + "/reference_0.6.txt", delimiter=',', skiprows=0)  
    
    # cps_obs = cps_training(
    #     omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,  
    #     nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim, dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states, 
    #     via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2, kh=args.kh
    # )   
    # cps_obs.preference_encoding(downsampled_real_pos)   
    
    # via_num = 4  
    # # print(path_ref[149, :]) 
    # # mid_point_list = [[0.63, 0.00]]   # index 6  
    # # mid_point_list = [[0.50, 0.0]]   # index 3  
    # mid_point_list = [[35, 1.64]]  # index 0 
    # mid_index = 135   
    # via_index_list = [0, 80, mid_index, 199]      
    # # via_time = [t_s, t_s + cps_training.dt, t_v, t_e-cps_training.dt, t_e]   
    # # via_time = np.array(via_index_list)/cps_obs.T * cps_obs.dt   
    # via_time = np.array(via_index_list)/cps_obs.nb_data * cps_obs.T   
    # via_points = np.zeros((via_num, 2))    
    # via_var_list = []   
    # for index in range(via_num):    
    #     via_index = via_index_list[index]    
    #     via_points[index, :cps_obs.output_dim] = cps_obs.mu_gmr[via_index, :cps_obs.output_dim]        
    #     via_var = 1E-6 * np.eye(cps_obs.output_dim)      
    #     via_var_list.append(via_var)    
    #     if index == 2:    
    #         via_points[index, :cps_obs.output_dim] = mid_point_list[0]  
    #         via_var = 0.001 * np.eye(cps_obs.output_dim)  
    #         # via_var = cps_obs.sigma_gmr[via_index, :, :]       
    #         via_var_list.append(via_var)        
    #         print("via var :\n", via_var)        
    # via_points[1, :] = [0.2, 0.2]  
    
    # ####################### kmp #######################
    # cps_obs.generate_trajectory_from_obs(
    #     via_time=via_time, 
    #     via_points=via_points, 
    #     via_var_list=via_var_list, 
    #     via_index_list=via_index_list
    # )   
    
    # fig_name = path_pattern + '_reproduced_' + str(iteration_index)    
    # plot_via_points(
    #     ref_data=ref_path,       
    #     real_data=downsampled_real_pos,     
    #     nb_via_points=via_num,        
    #     via_points=via_points,   
    #     via_index_list=via_index_list,       
    #     nb_samples=args.nb_samples,    
    #     mu_gmr=cps_obs.mu_gmr_plot,    
    #     mu_kmp=None,       
    #     sigma_gmr=cps_obs.sigma_gmr_plot,         
    #     sigma_kmp=None,         
    #     gmr_model=cps_obs.gmr_model,     
    #     Y_obs=None,   
    #     mu_posterior=None,   
    #     mu_gp_rshp=None,    
    #     sigma_gp_rshp=None,    
    #     obs_center=None,     
    #     obs_r=None,     
    #     start=None,  
    #     end=None,   
    #     x_lim=[0.1, 0.7],   
    #     y_lim=[-0.3, 0.3],   
    #     x_label='Y[m]', 
    #     y_label='X[m]',   
    #     save_fig=True,    
    #     fig_path='../data/figures', 
    #     fig_name=fig_name      
    # )   
    ################################################# 
    #################################################   
    # # mode_list     = ['0', '1', '2']   
    # mode_list     = ['1', '5', '9']       
    # method_list   = ['Ours', 'Baseline 1', 'Baseline 2']   
    # # name_list     = [['triangle0', 'triangle1', 'triangle2'], ['bind0', 'bind1', 'bind2'], ['bind0', 'bind1', 'bind4']]  
    # # path_list     = ['KMP_data', 'Baseline1 3', 'Baseline2-patient-new']  
    # # name_list     = [['iteration1', 'iteration2', 'iteration3'], ['bind0', 'bind1', 'bind2'], ['bind0', 'bind1', 'bind4']]  
    # # path_list     = ['triangle_kmp', 'Baseline1 3', 'Baseline2-patient-new']  
    # name_list     = [['iteration1', 'iteration3', 'iteration4'], ['tri_band1', 'tri_band2', 'tri_band3'], ['bind0', 'bind1', 'bind2']]
    # # name_list     = [['iteration1', 'iteration5', 'iteration9'], ['tri_band1', 'tri_band2', 'tri_band3'], ['rec_band1', 'rec_band2', 'rec_band3']]  
    # path_list     = ['triangle_kmp', 'Baseline1 4', 'Baseline2-patient-new']     
    # metric_1_data = {} 
    # metric_2_data = {}        
    
    # nb_data       = 200
    # num_gait_list = [5, 3, 3]    
    
    # color_list    = ['b', 'k', 'green']
    # fig, axs = plt.subplots(1, 1, figsize=(12, 5))        
    # for method_index, method in enumerate(method_list): 
    #     mode_force_data  = {}  
    #     mode_smooth_data = {}   
    #     num_gait = num_gait_list[method_index]  
    #     for mode_index, mode in enumerate(mode_list):  
    #         episode_force_data  = {}  
    #         episode_smooth_data = {}    
    #         impedance_path = np.loadtxt("../data/" + path_list[method_index] + "/" + name_list[method_index][mode_index] + ".txt", delimiter=',', skiprows=0)  
            
    #         plt.plot(impedance_path[:, 3], label='real', linewidth=5, color=color_list[method_index])   
    #         plt.plot(impedance_path[:, 4], label='real', linewidth=5, color=color_list[method_index])   
            
    #         idx = np.linspace(0, impedance_path.shape[0]-1, nb_data * num_gait, dtype=int)   
    #         downsampled_impedance_path = impedance_path[idx]     
    #         # force_data = np.linalg.norm(impedance_path[:1000, 3:5], ord=2, axis=1)   
    #         force_data = np.linalg.norm(downsampled_impedance_path[:, 3:5], ord=2, axis=1)   
            
    #         force_list = force_data.reshape(nb_data, num_gait)     
    #         force_norm = np.linalg.norm(force_list, ord=2, axis=0)    
            
    #         print("force_norm :", force_norm.shape)  
    #         # traj_data  = impedance_path[:1000, 3:5]   
    #         traj_data  = downsampled_impedance_path[:, :3]   
    #         for episode_index in range(num_gait):  
    #             episode_force_data[episode_index]  = force_norm[episode_index] 
    #             episode_smooth_data[episode_index] = spectral_arc_length(traj_data[episode_index*nb_data:(episode_index+1)*nb_data,:], 10)  
            
    #         # print("force data :", force_data.shape)  
    #         # print("force list :", np.linalg.norm(force_list, ord=2, axis=0))    
    #         mode_force_data[mode]  = episode_force_data
    #         mode_smooth_data[mode] = episode_smooth_data
        
    #     metric_1_data[method] = mode_force_data  
    #     metric_2_data[method] = mode_smooth_data  
    
    # plt.show()   
    
    # plot_comparison_metrics(
    #     power_data          = metric_1_data,  
    #     mode_list           = mode_list,   
    #     method_list         = method_list,  
    #     # num_gait            = 5,    
    #     metric_name         = r'$M_1$',   
    #     save_path           = '../data/figures/comparison_metric_1_tri' 
    # )   
    
    # plot_comparison_metrics(
    #     power_data          = metric_2_data,  
    #     mode_list           = mode_list,   
    #     method_list         = method_list,  
    #     # num_gait            = 5,  
    #     num_gait_list       = [5, 3, 3],  
    #     metric_name         = r'$M_2$',   
    #     save_path           = '../data/figures/comparison_metric_2_tri' 
    # )       
    #################################################
    # name = [0.28, 0.36, 0.44, 0.52]  # 50, 100, 150, 200
    # # fig, axs = plt.subplots(1, 1, figsize=(5, 5))    
    # fig, axs = plt.subplots(1, 1, figsize=(12, 5))  
    # for i in range(len(name)):  
    #     position_data = np.loadtxt("../data/Baseline1 2/triangle_" + str(name[i])+ ".txt", delimiter=',', skiprows=0)[:, :3] 
    #     force_data    = np.loadtxt("../data/Baseline1 2/triangle_" + str(name[i])+ ".txt", delimiter=',', skiprows=0)[:, 3:6]   
    #     idx = np.linspace(0, position_data.shape[0]-1, 600, dtype=int)
    #     downsampled_position_data = position_data[idx]       
    #     downsampled_force_data    = force_data[idx]    
    #     print(downsampled_position_data.shape, downsampled_force_data.shape)  
          
    #     # baseline_data = np.loadtxt("../data/Baseline1/" + str(name[i])+ ".txt", delimiter=',', skiprows=0)  
    #     # plt.plot(baseline_data[:, 0], baseline_data[:, 1], linewidth=5, label="imp" + str(i))    
    #     plt.plot(downsampled_force_data[:, 0], linewidth=5, label="imp" + str(i))    
    # # plt.plot(Yhat, label='Yhat', color='gray', linewidth=2)    
    # plt.legend() 
    # plt.show()   
    
    #################################################
    # name = [0.28, 0.36, 0.44, 0.52]  # 50, 100, 150, 200  
    # our_impedance = np.loadtxt("../data/KMP_data/triangle_0.5.txt", delimiter=',', skiprows=0)[::10, :2]  
    # real_path_patient    = np.loadtxt("../data/Baseline2-patient-new/bind3_2.txt", delimiter=',', skiprows=0)[::10, :2]  
    # real_path_therapist  = np.loadtxt("../data/Baseline2-therapist-new/bind3_2.txt", delimiter=',', skiprows=0)[::10, :2]    
    
    # # real_path_patient    = np.loadtxt("../data/Baseline2-patient-new/triangle_0.5.txt", delimiter=',', skiprows=0)[::10, :2]  
    # # real_path_therapist  = np.loadtxt("../data/Baseline2-therapist-new/triangle_0.5.txt", delimiter=',', skiprows=0)[::10, :2] 
    # print(real_path_patient.shape, real_path_therapist.shape)  
    # # print(our_impedance.shape, real_path_patient.shape, real_path_therapist.shape)   
    # print(spectral_arc_length(our_impedance, 8)) 
    # print(spectral_arc_length(real_path_patient, 8), spectral_arc_length(real_path_therapist, 8)) 
    
    # idx = np.linspace(0, real_path_patient.shape[0]-1, 1000, dtype=int)
    # downsampled_path_patient = real_path_patient[idx] 
    # downsampled_path_therapist = real_path_therapist[idx]  
    # print(real_path_patient.shape, real_path_therapist.shape)   
    

    ################################################# 
    real_path_patient  = np.loadtxt("../data/data_figure_1/patient_data.txt", delimiter=',', skiprows=0)[:, :2]  
    real_path_therapist  = np.loadtxt("../data/data_figure_1/therapist_data.txt", delimiter=',', skiprows=0)[:, :2] 
    print(real_path_patient.shape, real_path_therapist.shape)
    
    ref_path  = np.loadtxt("../data/data_triangle/reference_0.6.txt", delimiter=',', skiprows=0)   
    
    idx = np.linspace(0, real_path_patient.shape[0]-1, 1000, dtype=int)
    downsampled_path_patient = real_path_patient[idx]
    downsampled_path_therapist = real_path_therapist[idx] 
    cps_obs = cps_training(
        omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,  
        nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim, dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states, 
        via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2, kh=args.kh
    )   
    cps_obs.preference_encoding(downsampled_path_patient)    
    
    via_num = 4  
    mid_point_list = [[0.35, 0.0164]] 
    mid_index = 149 
    via_index_list = [0, 100, mid_index, 199]      
    via_time = np.array(via_index_list)/cps_obs.nb_data * cps_obs.T   
    via_points = np.zeros((via_num, 2))    
    via_var_list = []   
    for index in range(via_num):    
        via_index = via_index_list[index]    
        via_points[index, :cps_obs.output_dim] = cps_obs.mu_gmr[via_index, :cps_obs.output_dim]        
        via_var = 1E-6 * np.eye(cps_obs.output_dim)      
        via_var_list.append(via_var)    
        if index == 2:    
            via_points[index, :cps_obs.output_dim] = mid_point_list[0]  
            via_var = 0.001 * np.eye(cps_obs.output_dim)  
            # via_var = cps_obs.sigma_gmr[via_index, :, :]       
            via_var_list.append(via_var)        
            print("via var :\n", via_var)      
    
    cps_obs.generate_trajectory_from_obs(
        via_time=via_time, 
        via_points=via_points, 
        via_var_list=via_var_list, 
        via_index_list=via_index_list
    )   
    from cps_learning_main import plot_figure_1_b 
    plot_figure_1_b(    
        ref_data=ref_path,      
        real_data_patient=real_path_patient,   
        real_data_therapist=real_path_therapist,     
        nb_via_points=via_num,     
        via_points=via_points, 
        via_index_list=via_index_list,   
        nb_samples=None,   
        mu_gmr=cps_obs.mu_gmr_plot,   
        mu_kmp=cps_obs.mu_kmp,    
        sigma_gmr=cps_obs.sigma_gmr_plot,        
        sigma_kmp=cps_obs.sigma_kmp,       
        gmr_model=None,    
        Y_obs=None,   
        mu_posterior=None,   
        mu_gp_rshp=None,    
        sigma_gp_rshp=None,    
        obs_center=None,     
        obs_r=None,     
        start=None,  
        end=None,   
        x_lim=X_LIM,   
        y_lim=Y_LIM,  
        y_label='Y[mm]', 
        x_label='X[mm]',
        font_name='G',    
        save_fig=None,    
        fig_path='../data/figures', 
        fig_name='figure_2_b'    
    )    
    ################################################   