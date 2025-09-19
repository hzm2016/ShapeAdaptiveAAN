from matplotlib.pyplot import title
from numpy.lib import NumpyVersion
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('TkAgg')
import numpy as np
import math
import os

import ctypes
import time
import glob
import scipy
import argparse
from sklearn.metrics import mean_squared_error
import os
import sys
sys.path.append("..")

from kmp.demo_GMR import *   
# from plot_main import *

import scipy.io as scio

import seaborn as sns

# sns.set(font_scale=1.5)   
np.set_printoptions(precision=4)



def plot_mean_var_fig(font_name='G', nb_samples=5, nb_data=200, Xt=None, Y=None, mu_gmr=None, sigma_gmr=None,
                      pred_gmr=None, pred_sigma=None, ref_data=None, via_points=None, via_time=None):
    plt.figure(figsize=(14, 5))
    font_size = 15
    plt.subplot(1, 3, 1)
    for p in range(nb_samples):
        plt.plot(Y[p * nb_data:(p + 1) * nb_data, 0], Y[p * nb_data:(p + 1) * nb_data, 1], color=[.7, .7, .7])
        plt.scatter(Y[p * nb_data, 0], Y[p * nb_data, 1], color=[.7, .7, .7], marker='X', s=80)

    plt.plot(mu_gmr[:, 0], mu_gmr[:, 1], color=[0.20, 0.54, 0.93], linewidth=3)
    plt.scatter(mu_gmr[0, 0], mu_gmr[0, 1], color=[0.20, 0.54, 0.93], marker='X', s=80)
    plot_gmm(mu_gmr[:, :2], sigma_gmr[:, :2, :2], alpha=0.05, color=[0.20, 0.54, 0.93])

    # plt.plot(ref_data[1, :], ref_data[0, :], color="black", linewidth=3)   
    for i in range(via_points.shape[0]):
        # plt.plot(mu_posterior[i][0], mu_posterior[i][1], color=[0.64, 0., 0.65], linewidth=1.5)  
        plt.scatter(via_points[i, 0], via_points[i, 1], color=[0.64, 0., 0.65], marker='X', s=80)

        # pred value  
    plt.plot(pred_gmr[:, 0], pred_gmr[:, 1], color=[0.20, 0.54, 0.93], linewidth=3, linestyle='--')

    ax = plt.gca()

    plt.ylabel("X[mm]", fontsize=15)
    plt.xlabel("Y[mm]", fontsize=15)
    # ax.set_xlim(-30.0, 30.0)         
    # ax.set_ylim(-30.0, 30.0)      
    plt.locator_params(nbins=3)
    plt.tick_params(labelsize=15)
    plt.tight_layout()

    ax_2 = plt.subplot(1, 3, 2)
    # plt.figure(figsize=(5, 4))  
    for p in range(nb_samples):
        plt.plot(Xt[:nb_data, 0], Y[p * nb_data:(p + 1) * nb_data, 0], color=[.7, .7, .7])

    plt.plot(Xt[:, 0], mu_gmr[:, 0], color=[0.20, 0.54, 0.93], linewidth=3)
    plt.plot(Xt[:, 0], pred_gmr[:, 0], color=[0.93, 0.54, 0.20], linewidth=3, linestyle='--')
    miny = mu_gmr[:, 0] - np.sqrt(sigma_gmr[:, 0, 0])
    maxy = mu_gmr[:, 0] + np.sqrt(sigma_gmr[:, 0, 0])
    plt.fill_between(Xt[:, 0], miny, maxy, color=[0.20, 0.54, 0.93], alpha=0.3)
    for i in range(via_points.shape[0]):
        # plt.plot(mu_posterior[i][0], mu_posterior[i][1], color=[0.64, 0., 0.65], linewidth=1.5)  
        plt.scatter(via_time[i], via_points[i, 0], color=[0.64, 0., 0.65], marker='X', s=80)

        # plt.plot(Xt[:, 0], mu_gmr[:, 0] + ref_data[1, :], color="green", linewidth=3)
    # plt.plot(Xt[:, 0], -1 * ref_data[1, :], color="black", linewidth=3)   

    # ax_2 = plt.gca()
    # ax_2.set_ylim([-30., 30.]) 
    plt.xlabel('$t$', fontsize=font_size)
    plt.ylabel('$y_1$', fontsize=font_size)
    plt.tick_params(labelsize=font_size)
    plt.tight_layout()
    # plt.savefig('figures/GMR_' + font_name + '_1.png', bbox_inches='tight', pad_inches=0.0)  

    ax_3 = plt.subplot(1, 3, 3)
    # plt.figure(figsize=(5, 4))   
    for p in range(nb_samples):
        plt.plot(Xt[:nb_data, 0], Y[p * nb_data:(p + 1) * nb_data, 1], color=[.7, .7, .7])

    plt.plot(Xt[:, 0], mu_gmr[:, 1], color=[0.20, 0.54, 0.93], linewidth=3)
    plt.plot(Xt[:, 0], pred_gmr[:, 1], color=[0.93, 0.54, 0.20], linewidth=3, linestyle='--')
    miny = mu_gmr[:, 1] - np.sqrt(sigma_gmr[:, 1, 1])
    maxy = mu_gmr[:, 1] + np.sqrt(sigma_gmr[:, 1, 1])
    plt.fill_between(Xt[:, 0], miny, maxy, color=[0.20, 0.54, 0.93], alpha=0.3)
    for i in range(via_points.shape[0]):
        # plt.plot(mu_posterior[i][0], mu_posterior[i][1], color=[0.64, 0., 0.65], linewidth=1.5)  
        plt.scatter(via_time[i], via_points[i, 1], color=[0.64, 0., 0.65], marker='X', s=80)

        # plt.plot(Xt[:, 0], mu_gmr[:, 1] + ref_data[0, :], color="green", linewidth=3)
    # plt.plot(Xt[:, 0], -1 * ref_data[0, :], color="black", linewidth=3) 

    # ax_3 = plt.gca()
    # ax_3.set_ylim([-30., 30.])
    plt.xlabel('$t$', fontsize=font_size)
    plt.ylabel('$y_2$', fontsize=font_size)
    plt.tick_params(labelsize=font_size)
    plt.tight_layout()
    # plt.savefig('figures/GMR_' + font_name + '_2.png', bbox_inches='tight', pad_inches=0.0)  

    plt.savefig('figures/GMR_' + font_name + '.png', bbox_inches='tight', pad_inches=0.0)
    plt.show()


def plot_via_points(
        font_name='G',
        nb_posterior_samples=None,
        via_points=None,
        mu_gmr=None,
        pred_gmr=None,
        sigma_gmr=None,
        sigma_kmp=None
):
    plt.figure(figsize=(5, 5))
    # font_size = 15 
    # for p in range(nb_samples):  
    #     plt.plot(Y[p*nb_data:(p+1)*nb_data, 0], Y[p*nb_data:(p+1)*nb_data, 1], color=[.7, .7, .7])
    #     plt.scatter(Y[p*nb_data, 0], Y[p*nb_data, 1], color=[.7, .7, .7], marker='X', s=80)

    plt.scatter(via_points[0, 0], via_points[0, 1], color='red', marker='X', s=80, label='start-points')
    for i in range(1, nb_posterior_samples):
        # plt.plot(mu_posterior[i][0], mu_posterior[i][1], color=[0.64, 0., 0.65], linewidth=1.5)  
        plt.scatter(via_points[i, 0], via_points[i, 1], color=[0.64, 0., 0.65], marker='X', s=80, label='via-points')

        # ori value
    plt.plot(mu_gmr[:, 0], mu_gmr[:, 1], color=[0.20, 0.94, 0.54], linewidth=3)
    plot_gmm(mu_gmr[:, :2], sigma_gmr[:, :2, :2], alpha=0.1, color=[0.20, 0.93, 0.54])

    # pred value  
    plt.plot(pred_gmr[:, 0], pred_gmr[:, 1], color=[0.20, 0.54, 0.93], linewidth=3, linestyle='--')
    plot_gmm(pred_gmr[:, :2], sigma_kmp[:, :2, :2] * 0.5, alpha=0.1, color=[0.20, 0.54, 0.93])

    # plt.scatter(mu_gmr[0, 0], mu_gmr[0, 1], color='black', marker='X', s=80)  
    # print(mu_gmr.shape) 
    # print("mu_gmr : ", mu_gmr)
    # print("pred_gmr : ", pred_gmr)    
    # plot_gmm(mu_gmr[:, :2], sigma_gmr[:, :2, :2], alpha=0.05, color=[0.20, 0.54, 0.93])    

    obs_center = np.array([0, 18])
    draw_circle_obs = plt.Circle(obs_center, 5, fill=True, color='black')
    # plt.text(center_point_left[0]-1, center_point_left[1]-4, 'Impaired')     
    plt.gcf().gca().add_artist(draw_circle_obs)

    ax = plt.gca()
    plt.ylabel("X[mm]", fontsize=font_size)
    plt.xlabel("Y[mm]", fontsize=font_size)
    plt.legend()
    # ax.set_xlim(-20.0, 20.0)       
    # ax.set_ylim(-20.0, 20.0)  
    # ax.set_xlim(-30.0, 30.0)       
    # ax.set_ylim(-30.0, 30.0)  
    # axes.set_xlim([-14, 14.])   
    # axes.set_ylim([-14., 14.])   
    # plt.xlabel('$y_1$', fontsize=30)   
    # plt.ylabel('$y_2$', fontsize=30)   
    plt.locator_params(nbins=3)
    plt.tick_params(labelsize=font_size)
    plt.tight_layout()
    # plt.savefig('wrist_paper/figure/sec_5/GMR_via_points_' + font_name + '.png', bbox_inches='tight', pad_inches=0.0)   
    # plt.savefig('GMR_via_points_' + font_name + '.pdf', bbox_inches='tight', pad_inches=0.0)
    plt.show()


def obstacle_avoidance(
    ):
        # fig = plt.figure(figsize=(6, 4))
        # ax = fig.add_subplot(111)
        data_list_x = []
        data_list_y = []
        for i in range(1, 4):
            path_x = './data/Obstacle_DATA/H30D30_' + str(i) + '_x.mat'
            path_y = './data/Obstacle_DATA/H30D30_' + str(i) + '_y.mat'
            data_x = list(scio.loadmat(path_x).values())[-1]
            data_y = list(scio.loadmat(path_y).values())[-1]
            # print("shape_y :", list(data_y.keys())[3])          
            # print("shape_x :", list(data_x.keys())[3])         
            # print("shape_y :", np.array(data_y['toe_p3']).shape)       
            # print("shape_x :", np.array(data_x['toe_p1']).shape)        

            # ax.plot(data_x, label='x')   
            # ax.plot(data_y, label='y')   
            #  ///////////////////////////////////////////////////     
            data_list_x.append(np.array(data_x)[::2][50:])
            data_list_y.append(np.array(data_y)[::2][50:])
        data_list_x = np.array(data_list_x)
        data_list_y = np.array(data_list_y)
        print("data_list_x :", np.array(data_list_x).shape)
        nb_data = 200
        nb_samples = 3
        nb_states = 5

        nb_data_sup = 0
        dt = 0.01
        demodura = dt * nb_data
        # print("demodura :", demodura)     

        # model parameter     
        input_dim = 1
        output_dim = 2

        # resampled_theta_t = joint_data[::resample_index, :]     
        # demos = resampled_theta_t[:1000, :]       
        # ref_data = joint_data[::resample_index, start_1:start_1+3]       
        # ref_data = np.load('./data/wrist_demo/save_data/ilc_data/tracking_epi_joint_5_des.npy', allow_pickle=True)
        # print("ref_data :", ref_data)     
        # ori_stiff_data = ori_stiff_data[::resample_index, :]       
        # ori_stiff_data = ori_stiff_data[:nb_data, :]       
        # ref_data = ref_data[:nb_data, :]      
        demos_t = [np.arange(nb_data)[:, None] for i in range(nb_samples)]
        print("demos_t :", np.array(demos_t[0]).shape)

        # # Stack time and position data
        # demos_tx = [np.hstack([demos_t[i] * dt, demos[i, 1, :][:, None], demos[i, 0, :][:, None]]) for i in range(nb_samples)]
        # print("demos_tx :", np.array(demos_tx).shape)      

        # Stack time and position data      
        demos_tx = [np.hstack([demos_t[i] * dt, data_list_x[i], data_list_y[i]]) for i in range(nb_samples)]
        # demos_tx = [np.hstack([demos_t[i] * dt, demos[i*nb_data:(i+1)*nb_data, 1][:, None], demos[i*nb_data:(i+1)*nb_data, 0][:, None]]) for i in range(nb_samples)]
        #  demos_tx = [np.hstack([demos_t[i] * dt, demos[i*nb_data:(i+1)*nb_data, 1][:, None], demos[i*nb_data:(i+1)*nb_data, 0][:, None]]) for i in range(nb_samples)]
        # , demos[i*nb_data:(i+1)*nb_data, 2][:, None]   
        # print("demos_tx :", np.array(demos_tx).shape)     

        # real_joint_data = [np.hstack([-1 * demos[i*nb_data:(i+1)*nb_data, 0][:, None], -1 * demos[i*nb_data:(i+1)*nb_data, 1][:, None], demos[i*nb_data:(i+1)*nb_data, 2][:, None]]) for i in range(nb_samples)]
        # print("real_joint_data :", np.array(real_joint_data).shape)   

        # real_joint_error = real_joint_data - ref_data.T       
        # print("real_joint_error :", real_joint_error.shape)        

        # Stack demos    
        demos_np = demos_tx[0]
        print("demos_np :", demos_np.shape)

        for i in range(1, nb_samples):
            demos_np = np.vstack([demos_np, demos_tx[i]])
        print("demos_np :", demos_np.shape)

        X = demos_np[:, 0][:, None]
        Y = demos_np[:, 1:]
        print('X shape: ', X.shape, 'Y shape: ', Y.shape)

        # Test data   
        Xt = dt * np.arange(nb_data + nb_data_sup)[:, None]

        mu_gmr, sigma_gmr, gmr_model = GMR_pred(
            demos_np=demos_np,
            X=X,
            Xt=Xt,
            Y=Y,
            nb_data=nb_data,
            nb_samples=nb_samples,
            nb_states=nb_states,
            input_dim=input_dim,
            output_dim=output_dim,
            data_name='kevin_obstacle_avoid'
        )

        # # // wrist robot
        viaNum = 2
        viaFlag = np.ones(viaNum)
        via_time = np.zeros(viaNum)
        via_points = np.zeros((viaNum, output_dim))

        via_time[0] = dt
        via_points[0, :] = np.array([0.6, 0.0])
        via_time[1] = 0.7
        via_points[1, :] = np.array([1.2, 0.8])

        via_var = 1E-5 * np.eye(output_dim)
        # # via_var = 1E-6 * np.eye(4)  
        # # via_var[2, 2] = 1000   
        # # via_var[3, 3] = 1000   
        # ///////////////////////////////////////////

        ori_refTraj, refTraj, kmpPredTraj = KMP_pred(
            Xt=Xt,
            mu_gmr=mu_gmr,
            sigma_gmr=sigma_gmr,
            viaNum=2,
            viaFlag=viaFlag,
            via_time=via_time,
            via_points=via_points,
            via_var=via_var,
            dt=dt,
            #len=args.nb_data,
            lamda_1=1,
            lamda_2=60,
            kh=6,
            output_dim=output_dim,
            dim=1,
            data_name='kevin_obstacle_avoid'
        )

        # plot_via_points(
        #     font_name='kevin_obstacle_avoid',
        #     nb_posterior_samples=viaNum,
        #     via_points=via_points,
        #     mu_gmr=ori_refTraj['mu'],
        #     pred_gmr=kmpPredTraj['mu'],
        #     sigma_gmr=ori_refTraj['sigma'],
        #     sigma_kmp=kmpPredTraj['sigma']
        # )
        
        plot_mean_var_fig(font_name='kevin_obstacle_avoid', nb_samples=nb_samples, nb_data=200, Xt=Xt, Y=Y,
                          mu_gmr=ori_refTraj['mu'], sigma_gmr=ori_refTraj['sigma'], pred_gmr=kmpPredTraj['mu'],
                          pred_sigma=kmpPredTraj['sigma'], ref_data=None, via_points=via_points, via_time=via_time)

        # plot_raw_data(font_name='kevin_obstacle_avoid', nb_samples=nb_samples, nb_dim=output_dim, nb_data=nb_data, X=X, Y=Y, mu_gmr=mu_gmr, sigma_gmr=sigma_gmr, ref_data=None)  
        
        # plot_GMM_raw_data(font_name='kevin_obstacle_avoid', nb_samples=3, nb_data=200, Y=Y, gmr_model=gmr_model)

        # plt.ylabel("X[mm]")
        # plt.xlabel("Y[mm]")
        # # ax.set_xlim(-25.0, 25.0)       
        # # ax.set_ylim(-25.0, 25.0) 

        # plt.tight_layout()
        # # plt.axis('equal')      
        # plt.legend(loc="upper right")

        # plt.savefig('figures/GMR_obs_12.png', bbox_inches='tight', pad_inches=0.0)
        # plt.show()


if __name__ == "__main__":  
    obstacle_avoidance()
