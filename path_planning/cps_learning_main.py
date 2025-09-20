import numpy as np   
from numpy.fft import rfft, rfftfreq        
import math       
import os    
import scipy.io as scio       
import ctypes    
import time     
import glob     
import scipy      
import argparse      
import matplotlib    
from matplotlib.pyplot import title          
import seaborn as sns         
from scipy.io import loadmat         
from sklearn.metrics import mean_squared_error         
import pandas as pd     

from kmp.demo_GMR import *     
# from .utils_functions import *      
# from utils.gp_coregionalize_with_mean_regression import GPCoregionalizedWithMeanRegression
# from utils.gmr_mean_mapping import GmrMeanMapping    
# from utils.gmr_kernels import Gmr_based_kernel
# from GMRbasedGP.plot_functions import *    

matplotlib.rcParams['pdf.fonttype'] = 42    
matplotlib.rcParams['ps.fonttype']  = 42   
# matplotlib.rcParams['text.usetex'] = True     

################################# 
plt.rcParams['font.weight']      = 'bold'   
plt.rcParams['axes.labelweight'] = 'bold'     

sns.set(palette="muted", font_scale=1.6, color_codes=True)     
custom_params = {"axes.spines.right": False, "axes.spines.top": False} 
# sns.set_style("white")   
# custom_params = {"axes.spines.right": False, "axes.spines.top": False}    
sns.set_theme(style="ticks", font_scale=1.6, rc=custom_params) 

# sns.set(font_scale=1.5)     
np.set_printoptions(precision=4)          
from cps.reps import *           

# X_LIM = [-21.0, 21.0]   
# Y_LIM = [-21.0, 21.0]   

# X_LIM = [-30.0, 30.0]   
# Y_LIM = [-30.0, 30.0]   

X_LIM = [-0.2, 0.2]      
Y_LIM = [0.35, 0.75]       

# X_LIM = [-17.0, 17.0]   
# Y_LIM = [-17.0, 17.0]    
font_size = 18

sigma_scale = np.array([[40, 1], [1, 40]])       
# sigma_scale = np.array([[1, 1], [1, 1]])      

sigma_scale_2 = np.array([[20, 1], [1, 20]])      

minimal_sigma = np.array([[0, 0], [0, 0]])       

color_list = ["#9b59b6", "#3498db", "#95a5a6", "#e74c3c", "#34495e", "#2ecc71"]    
color_viapoints_list = ["#FFB6C1", "#FFC0CB", "#DC143C", "#FFF0F5", "#DB7093", "#FF69B4"]      



def spectral_arc_length(
    x, fs, *, is_velocity=False, cutoff_hz=None, detrend=True, eps=1e-8,
    return_spectrum=False
):
    """
    Compute Spectral Arc-Length (SAL) smoothness metric.
    Reference intuition: smoother movements concentrate velocity power at low frequencies,
    yielding a shorter (less negative) log-spectrum arc-length.
    
    Parameters
    ----------
    x : (T,) or (T,D) array-like
        Position (default) or velocity time-series. If position, speed is computed internally.
    fs : float
        Sampling frequency in Hz.
    is_velocity : bool, default False
        If True, interpret x as velocity; otherwise compute velocity from position by gradient.
    cutoff_hz : float or None, default None
        Max frequency (Hz) to include in the arc-length. If None, use Nyquist (fs/2).
        In upper-limb rehab,常用 10–15 Hz 作为上限更稳健。
    detrend : bool, default True
        Remove mean from velocity before FFT.
    eps : float, default 1e-8
        Small offset for log-amplitude to avoid log(0).
    return_spectrum : bool, default False
        If True, also return (freqs, log_amp) used for SAL computation.

    Returns
    -------
    sal : float
        Spectral Arc-Length (usually a negative number; 越接近 0 表示越平滑).
    (freqs, log_amp) : tuple of arrays, optional
        Only returned if return_spectrum=True.
    """
    V = np.asarray(x, dtype=float)
    # Drop NaNs if any (keep contiguous finite samples)
    if V.ndim == 1:
        mask = np.isfinite(V)
        V = V[mask]
    else:
        mask = np.all(np.isfinite(V), axis=1)
        V = V[mask]

    if V.ndim == 1:
        # 1D signal
        if is_velocity:
            v = V
        else:
            v = np.gradient(V, 1.0/fs)
        speed = np.abs(v)
    else:
        # ND signal -> compute speed magnitude
        if is_velocity:
            v = V
        else:
            v = np.gradient(V, 1.0/fs, axis=0)
            # np.gradient on 2D returns list per axis if axis not set; enforce axis=0 above
            # Ensure v shape is (T, D)
            if isinstance(v, list):
                v = v[0]
        speed = np.linalg.norm(v, axis=1)

    # Detrend (remove mean)
    if detrend:
        speed = speed - np.mean(speed)

    N = speed.shape[0]
    if N < 4:
        raise ValueError("Time series too short for SAL (need at least 4 samples).")

    # Real FFT (one-sided)
    amp = np.abs(rfft(speed))
    freqs = rfftfreq(N, d=1.0/fs)

    # Remove DC (optional but common for SAL on velocity magnitude)
    if freqs.shape[0] > 1:
        amp[0] = 0.0

    # Apply cutoff
    if cutoff_hz is None:
        cutoff_hz = fs / 2.0
    sel = freqs <= cutoff_hz
    freqs_c = freqs[sel]
    amp_c = amp[sel]

    # Normalize frequency axis to [0,1] for scale invariance
    f_norm = (freqs_c - freqs_c.min()) / max(freqs_c.ptp(), eps)
    # Log amplitude (stability with eps)
    log_amp = np.log(amp_c + eps)

    # Arc-length on (f_norm, log_amp)
    df = np.diff(f_norm)
    da = np.diff(log_amp)
    # Arc length is negative by convention (so smoother -> closer to 0)
    sal = -np.sum(np.sqrt(df**2 + da**2))

    if return_spectrum:
        return sal, (freqs_c, log_amp)
    
    return sal


def plot_force_episode(
    force_data=None,  
    T_s       =0.001,
    fig_name  =None
):   
    plt.figure(figsize=(6, 3))   
    
    time_data = np.arange(0, force_data.shape[0]*T_s, T_s)       
    plt.plot(time_data, force_data[:, 0], color=color_list[0], linewidth=2.5, label=r'$F_x$')    
    plt.plot(time_data, force_data[:, 1], color=color_list[1], linewidth=2.5, label=r'$F_y$')    
    plt.ylabel('Force [N]', fontsize=font_size)         
    plt.xlabel('Time [s]', fontsize=font_size)         
             
    plt.xlim([0, time_data[-1]])        
    # plt.ylim(Y_LIM)        
    # axes.invert_yaxis()        
    
    plt.legend(
        loc="upper left", 
        bbox_to_anchor=(0.0, 1.25), 
        handlelength=1.5, 
        frameon=False, 
        ncol=3, 
        columnspacing=0.5, 
        handletextpad=0.4
    )         
    plt.locator_params(nbins=3)    
    plt.tick_params(labelsize=font_size)    
    plt.tight_layout()    
    plt.savefig('../data/figures/' + fig_name + '.pdf', bbox_inches='tight', dpi=1000, pad_inches=0.0)    
    plt.show()
    

def plot_velocity_episode(
    force_data=None,  
    T_s       =0.001,
    fig_name  =None
):   
    plt.figure(figsize=(6, 3))   
    
    time_data = np.arange(0, force_data.shape[0]*T_s, T_s)       
    plt.plot(time_data, force_data[:, 0], color=color_list[0], linewidth=2.5, label=r'$F_x$')    
    plt.plot(time_data, force_data[:, 1], color=color_list[1], linewidth=2.5, label=r'$F_y$')    
    plt.ylabel('Force [N]', fontsize=font_size)         
    plt.xlabel('Time [s]', fontsize=font_size)         
             
    plt.xlim([0, time_data[-1]])        
    # plt.ylim(Y_LIM)        
    # axes.invert_yaxis()        
    
    plt.legend(
        loc="upper left", 
        bbox_to_anchor=(0.0, 1.25), 
        handlelength=1.5, 
        frameon=False, 
        ncol=3, 
        columnspacing=0.5, 
        handletextpad=0.4
    )         
    plt.locator_params(nbins=3)    
    plt.tick_params(labelsize=font_size)    
    plt.tight_layout()    
    plt.savefig('../data/figures/' + fig_name + '.pdf', bbox_inches='tight', dpi=1000, pad_inches=0.0)    
    plt.show()

 
def plot_figure_1_b(    
    ref_data=None,     
    real_data_patient=None,   
    real_data_therapist=None,     
    nb_via_points=None,   
    via_points=None, 
    via_index_list=None,   
    nb_samples=None,   
    mu_gmr=None,   
    mu_kmp=None,   
    sigma_gmr=None,       
    sigma_kmp=None,       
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
    fig_path=None, 
    fig_name=''    
):  
    from matplotlib.ticker import MaxNLocator   
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))    
    
    if ref_data is not None: 
        axs[0].plot(ref_data[:, 0], ref_data[:, 1], label='Desired', linewidth=5, color='black')   
    axs[0].plot(real_data_patient[:, 0], real_data_patient[:, 1], label='Actual', color='gray', linewidth=3)        
    axs[0].set_xlabel('(a)')   
    axs[0].set_ylim([-0.3, 0.3])        
    axs[0].set_xlim([0.1, 0.7])    
    # axs[0].set_locator_params(nbins=3)    
    # axs[0].set_tick_params(labelsize=font_size)    
    axs[0].xaxis.set_major_locator(MaxNLocator(nbins=3))
    axs[0].yaxis.set_major_locator(MaxNLocator(nbins=3))
    axs[0].tick_params(axis='both', labelsize=font_size)  
    
    if mu_gmr is not None:      
        axs[0].plot(mu_gmr[:, 0], mu_gmr[:, 1], color=[0.20, 0.94, 0.54], linewidth=3, label="GMR")      
        # axs[0].scatter(mu_gmr[via_index_list, 0], mu_gmr[via_index_list, 1], color=[0.83, 0.06, 0.06], marker='o', s=80)   
        # plot_gmm(mu_gmr[:, :2], sigma_gmr[:, :2, :2] * 0.1, alpha=0.02, color=[0.20, 0.93, 0.54])   
    
    if mu_kmp is not None: 
        axs[0].plot(mu_kmp[:, 0], mu_kmp[:, 1], color='blue', linewidth=3, label="KMP")   
        
    if via_points is not None:  
        # plt.scatter(via_points[0, 0], via_points[0, 1], color=[0.64, 0., 0.65], marker='X', s=80, label='via-points')     
        for via_index in range(0, nb_via_points):  
            # plt.plot(mu_posterior[i][0], mu_posterior[i][1], color=[0.64, 0., 0.65], linewidth=1.5)  
            if via_index == 0:    
                axs[0].scatter(via_points[via_index, 0], via_points[via_index, 1], color=color_viapoints_list[2], marker='X', s=80, label='Via-point')   
            else: 
                axs[0].scatter(via_points[via_index, 0], via_points[via_index, 1], color=color_viapoints_list[2], marker='X', s=80)        

    # axs[0].set_ylabel('Hip Joint Position (deg)')         
    # axs[0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.20), ncol=4)  
    if ref_data is not None: 
        axs[1].plot(ref_data[:, 0], ref_data[:, 1], label='Desired Motion', linewidth=5, color='black')   
        
    axs[1].plot(real_data_therapist[:, 0], real_data_therapist[:, 1], label='Real Motion', color='gray', linewidth=3)    
    axs[1].set_xlabel('(b)')      
     
    # 在 (0.2,0.2) 画箭头指向 (0.8,0.8)
    axs[1].annotate("", xy=(0.5, 0.0), xytext=(0.3, 0.0), arrowprops=dict(arrowstyle="->", color="red", lw=4))  
    axs[1].annotate("", xy=(0.2, 0.25), xytext=(0.25, 0.1), arrowprops=dict(arrowstyle="->", color="red", lw=4))

    # axs[1].set_ylabel('Hip Joint Postion (deg)')  
    # axs[1].legend(loc='upper center', bbox_to_anchor=(0.5, 1.20), ncol=2)             
    axs[1].set_ylim([-0.3, 0.3])        
    axs[1].set_xlim([0.1, 0.7])    
    
    # 收集 legend 信息
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=6)  

    # plt.tight_layout()   
    plt.locator_params(nbins=3)    
    plt.tick_params(labelsize=font_size)    
    plt.tight_layout()   
    plt.savefig(fig_path + '/' + fig_name + '.pdf', bbox_inches='tight', dpi=1000, pad_inches=0.0)      
    plt.show()  


def plot_comparison_metrics(
    power_data          = None, 
    mode_list           = None,   
    method_list         = None,  
    episode_list        = None, 
    num_gait_list       = [5, 3, 3],    
    metric_name         = 'M_1',  
    x_label             = 'Therapy Iteration Number', 
    save_path           = None  
):  
    plt.figure(figsize=(6.0, 4.0))            
    axes = plt.gca()    
    
    # 自定义颜色映射
    custom_palette = {
        "Ours": "#8B0000",   
        "Baseline 1": "#222222", 
        "Baseline 2": "#623737"      
    }  
    # custom_palette = {
    #     "iter_0": "#8B0000",   
    #     "iter_1": "#222222"    
    # }    
    
    # dark_red = "#8B0000"   # 深红
    # highlight_red = "#B22222"  # 稍亮一点的暗红  
    power_comparison_pd = pd.DataFrame(columns=[metric_name, x_label, 'Method', 'Gait'])       
    for method_index, method in enumerate(method_list):    
        num_gait = num_gait_list[method_index]  
        for mode_index, mode in enumerate(mode_list):    
            for epi_index in range(num_gait):   
                # print(method, mode, epi_index, power_data[method][mode][epi_index])        
                power_comparison_pd.loc[len(power_comparison_pd)] = [power_data[method][mode][epi_index], mode, method, epi_index]       

    sns.barplot(
        data=power_comparison_pd, 
        x=x_label,  
        y=metric_name,   
        hue='Method', 
        palette=custom_palette
    )     
    
    plt.tight_layout()   
    plt.legend(ncols=len(method_list), handletextpad=0.2, handlelength=0.8, labelspacing=0.3, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.20))  
    # plt.ylim([0, 1]) 
    
    # plt.ylabel('Force[N]', fontsize=font_size)             
    # plt.xlabel('Characters', fontsize=font_size)       
    sns.despine()   
    
    if save_path is not None:       
        # plt.savefig(save_path + '/' + font_name + '.png', bbox_inches='tight', pad_inches=0.0)     
        plt.savefig(save_path + '.pdf', bbox_inches='tight', pad_inches=0.0, transparent=True, dpi=500)    
        plt.savefig(save_path + '.png', bbox_inches='tight', pad_inches=0.0, transparent=True, dpi=500)      
        print("save_path :", save_path)  
    plt.show()    
    
    
def plot_via_points(
    ref_data=None,     
    real_data=None,   
    nb_via_points=None,   
    via_points=None, 
    via_index_list=None,   
    nb_samples=None,   
    mu_gmr=None,   
    mu_kmp=None,   
    sigma_gmr=None,       
    sigma_kmp=None,       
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
    fig_path=None, 
    fig_name=''    
):   
    plt.figure(figsize=(5, 5))     
    axes = plt.gca()    
    
    nb_via_index = [0, 199, 399, 599, 799]  
     
    ##################  obs set  ###################### 
    if obs_center is not None:   
        draw_circle_obs = plt.Circle(obs_center, obs_r, fill=True, color=mycolors['lb'], alpha=0.6, label='c_'+str(obs_center))      
        # plt.text(center_point_left[0]-1, center_point_left[1]-4, 'Impaired')   
        plt.gcf().gca().add_artist(draw_circle_obs)     
        # # plt.text(center_point_left[0]-1, center_point_left[1]-4, 'Impaired')     
        # plt.gcf().gca().add_artist(draw_circle_obs)      

    ##################  ref data  ######################
    if ref_data is not None:   
        # nb_data = int(real_data.shape[0]//nb_samples)    
        # for i in range(1, nb_samples):   
        #     plt.plot(ref_data[(i-1)*nb_data:i*nb_data, 0], ref_data[(i-1)*nb_data:i*nb_data, 1], 
        #              color="black", linewidth=3, label=r'$x_r$')       
        plt.plot(ref_data[:, 0], ref_data[:, 1], color="black", linewidth=3, label=r'$x_e$')        
        # plt.scatter(ref_data[via_index_list, 0], ref_data[via_index_list, 1], color=[0.83, 0.06, 0.06], marker='o', s=80)   

    #################  real data  ######################    
    if real_data is not None:    
        nb_data = int(real_data.shape[0]//nb_samples)    
        # for p in range(len(real_data)-1, len(real_data)):       
        #     X = real_data[p][:, 0]       
        #     Y = real_data[p][:, 1]      
        #     plt.plot(X, Y, linewidth=2.5, color=mycolors[color_name[0]])    
        X = real_data[:, 0]        
        Y = real_data[:, 1]        
        # plt.plot(X, Y, linewidth=1.5, color=[.7, .7, .7])    
        for p in range(nb_samples):    
            if p == 0:    
                plt.plot(X[p * nb_data:(p + 1) * nb_data], Y[p * nb_data:(p + 1) * nb_data], color=[.7, .7, .7], label=r'$x_t$')    
            else:
                plt.plot(X[p * nb_data:(p + 1) * nb_data], Y[p * nb_data:(p + 1) * nb_data], color=[.7, .7, .7])   
            
            # plt.plot(X[p * nb_data], Y[p * nb_data], color=[.7, .7, .7], marker='o')    
            # plt.scatter(real_data[nb_via_index, 0], real_data[nb_via_index, 1], color='red', marker='X', s=80, label='start-points') 
         
    ################## trajectory deformation ##########    
    if mu_gmr is not None:      
        plt.plot(mu_gmr[:, 0], mu_gmr[:, 1], color=[0.20, 0.94, 0.54], linewidth=3, label=r'$\mu_{w}$')    
        # plt.scatter(mu_gmr[via_index_list, 0], mu_gmr[via_index_list, 1], color=[0.83, 0.06, 0.06], marker='o', s=80)   
          
        plot_gmm(mu_gmr[:, :2], sigma_gmr[:, :2, :2] * 0.1, alpha=0.01, color=[0.20, 0.93, 0.54])     
        # plot_gmm(mu_gmr[:, :2], sigma_gmr[:, :2, :2], alpha=0.5, color=[0.20, 0.93, 0.54])     
        # plot_gmm(np.array(gmr_model.mu)[:, 1:], np.array(gmr_model.sigma)[:, 1:, 1:], alpha=0.6, color=[0.1, 0.34, 0.73])     

        # # pred value  
        # plt.scatter(mu_kmp[0, 0], mu_kmp[0, 1], color='black', marker='X', s=80, label='start-points')   
        # plt.scatter(mu_kmp[196, 0], mu_kmp[196, 1], color='green', marker='X', s=80, label='end-points')   
    
    ################## trajectory deformation ########## 
    if mu_kmp is not None:     
        plt.plot(mu_kmp[:, 0], mu_kmp[:, 1], color=[0.20, 0.54, 0.93], linewidth=3, linestyle='--', label=r'$x_r$')      
        # plot_gmm(mu_kmp[:, :2], sigma_kmp[:, :2, :2] * 0.5, alpha=0.1, color=[0.20, 0.54, 0.93])    

        # plt.scatter(mu_gmr[0, 0], mu_gmr[0, 1], color='black', marker='X', s=80)   
        # plot_gmm(mu_gmr[:, :2], sigma_gmr[:, :2, :2], alpha=0.05, color=[0.20, 0.54, 0.93])    
    
        #################  via points  ######################    
    
    ################## trajectory deformation ########## 
    if via_points is not None:  
        # plt.scatter(via_points[0, 0], via_points[0, 1], color=[0.64, 0., 0.65], marker='X', s=80, label='via-points')     
        for via_index in range(0, nb_via_points):  
            # plt.plot(mu_posterior[i][0], mu_posterior[i][1], color=[0.64, 0., 0.65], linewidth=1.5)  
            if via_index == 0:    
                plt.scatter(via_points[via_index, 0], via_points[via_index, 1], color=color_viapoints_list[2], marker='X', s=80, label=r'$x_v$')   
            else: 
                plt.scatter(via_points[via_index, 0], via_points[via_index, 1], color=color_viapoints_list[2], marker='X', s=80)        

        # plt.text(via_points[1, 0] - 5.0, via_points[1, 1] + 0.5, r'$t_s$', size=font_size)   
        # plt.text(via_points[-2, 0] + 2.0, via_points[-2, 1] + 0.5, r'$t_e$', size=font_size)   
        
    ################## trajectory deformation ########## 
    if mu_posterior is not None:   
        nb_posterior_samples = len(mu_posterior)           
        for i in range(nb_posterior_samples):         
            plt.plot(mu_posterior[i][0], mu_posterior[i][1], color=[0.64, 0., 0.65], linewidth=1.5)     
            plt.scatter(mu_posterior[i][0, 0], mu_posterior[i][1, 0], color=[0.64, 0., 0.65], marker='X', s=80)      

        plt.plot(mu_gp_rshp[:, 0], mu_gp_rshp[:, 1], color=[0.83, 0.06, 0.06], linewidth=3.)   
        plt.scatter(mu_gp_rshp[0, 0], mu_gp_rshp[0, 1], color=[0.83, 0.06, 0.06], marker='X', s=80)   
        
        plot_gmm(mu_gp_rshp, sigma_gp_rshp, alpha=0.01, color=[0.83, 0.06, 0.06])  

        plt.scatter(Y_obs[:, 0], Y_obs[:, 1], color=[0, 0, 0], zorder=60, s=100)   
        
    if start != None:   
        # plot force    
        plt.arrow(start[0], start[1], end[0]-start[0], end[1]-start[1], fc='k', ec='k', 
                lw=3, length_includes_head=True, head_width=1.0, head_length=1.0, color='k') # fc='k', ec='k', lw=2, , length_includes_head=True, head_width=0.2, head_length=0.3, color='k'
        
        # plt.text(end[0] + 1.5, end[1] + 1.2, r'$F_h$', size=font_size)    
        plt.text(end[0] - 5.0, end[1] + 0.2, r'$F_h$', size=font_size)     

    plt.ylabel(y_label, fontsize=font_size)         
    plt.xlabel(x_label, fontsize=font_size)         
             
    plt.xlim(x_lim)         
    plt.ylim(y_lim)         
    # axes.invert_yaxis()        
    
    plt.legend(
        loc="upper left", 
        bbox_to_anchor=(-0.2, 1.2), 
        handlelength=1.0, 
        # framealpha=0.8, 
        frameon=False, 
        ncol=6, 
        fontsize=20, 
        columnspacing=0.5, 
        handletextpad=0.4
    )         
    plt.locator_params(nbins=3)    
    plt.tick_params(labelsize=font_size)    
    plt.tight_layout()   

    if save_fig:   
        print(fig_path + '/' + fig_name + '.pdf')    
        plt.savefig(fig_path + '/' + fig_name + '.pdf', bbox_inches='tight', dpi=1000, pad_inches=0.0)    
    
    plt.show()     


def gmr_mu_sigma(  
    demos_np=None,     
    Xt=None,      
    nb_samples=5,    
    nb_states=5,    
    input_dim=1,    
    output_dim=2    
):  
    in_idx = list(range(input_dim))   
    out_idx = list(range(input_dim, output_dim + input_dim))            

    # GMM + GMR   
    gmr_model = Gmr(nb_states=nb_states, nb_dim=input_dim+output_dim, in_idx=in_idx, out_idx=out_idx)  
    gmr_model.init_params_kbins(demos_np.T, nb_samples=nb_samples)     
    gmr_model.gmm_em(demos_np.T)     

    # GMR   
    mu_gmr = []    
    sigma_gmr = []     
    # sigma_gmr_1 = []       
    # sigma_gmr_2 = []     
    for i in range(Xt.shape[0]):  
        mu_gmr_tmp, sigma_gmr_tmp, H_tmp = gmr_model.gmr_predict(Xt[i])  
        mu_gmr.append(cp.deepcopy(mu_gmr_tmp))     
        # sigma_gmr_tmp = sigma_gmr_tmp   
        sigma_gmr.append(cp.deepcopy(sigma_gmr_tmp * sigma_scale + minimal_sigma))           
        # sigma_gmr_1.append(sigma_gmr_tmp[0, 0])  
        # sigma_gmr_2.append(sigma_gmr_tmp[1, 1])   
    
    mu_gmr = np.array(mu_gmr)  
    sigma_gmr = np.array(sigma_gmr)   
    return mu_gmr, sigma_gmr, gmr_model    


def kmp_mu_sigma(
    Xt=None,   
    mu_gmr=None,   
    sigma_gmr=None,    
    via_time=None,     
    via_index_list=5,   
    via_points=None,      
    via_var_list=None,   
    nb_data=200,    
    dt=0.01,     
    lambda_1=0.01,       
    lambda_2=0.6,       
    kh=6,    
    output_dim=2,      
    dim=2      
):  
    ########################################
    # via_time=None,     
    # via_index_list=5,   
    # via_points=None,      
    # via_var_list=None,   
    # nb_data=200,    
    # dt=0.01,     
    # lambda_1=0.01,      
    # lambda_2=0.6,       
    # kh=6,    
    # dim=2 
    ########################################    
    # ////////////////////////////////////////////////    
    
    All_Xt = dt * np.arange(nb_data)[:, None]       
    refTraj = {}    
    refTraj['t'] = All_Xt    
    refTraj['mu'] = mu_gmr     
    refTraj['sigma'] = sigma_gmr      

    ori_refTraj = {}      
    ori_refTraj['t'] = cp.deepcopy(All_Xt)       
    ori_refTraj['mu'] = cp.deepcopy(mu_gmr)        
    ori_refTraj['sigma'] = cp.deepcopy(sigma_gmr)        

    #  KMP parameters   
    # len = Xt.shape[0]     
    len = nb_data     

    # update reference trajectory using desired points
    newRef = refTraj      
    newLen = len      

    # print("newLen :", newRef.shape, newLen)    
    for Index, viaIndex in enumerate(via_index_list):      
        # print("Index :", Index)     
        via_var = via_var_list[Index]     
        newRef, newLen = kmp_insertPoint(newRef, newLen, via_time[Index], via_points[Index, :], via_var)    
    # print("via_point_after:", newRef['mu'].shape)   

    # Prediction using kmp   
    Kinv_1, Kinv_2 = kmp_estimateMatrix_mean_var(newRef, newLen, kh, lambda_1, lambda_2, dim, output_dim)  
    # print("Kinv_1 :", Kinv_1.shape)   

    # uncertainLen = 0.0 * len    
    # totalLen = int(len + uncertainLen)      
    totalLen = int(Xt.shape[0])     
    
    # kmpPredTraj  
    kmpPredTraj = {}    
    new_time_t = np.zeros((totalLen, 1))   
    new_mu_t = np.zeros((totalLen, output_dim))    
    new_sigma_t = np.zeros((totalLen, output_dim, output_dim))       

    # t, mu, sigma    
    for index in range(totalLen):    
        # t = index * dt   
        t = Xt[index]    
        kmp_mu, kmp_sigma = kmp_pred_mean_var(t, newRef, newLen, kh, Kinv_1, Kinv_2, lambda_2, dim, output_dim)    
        new_time_t[index, 0] = t   
        new_mu_t[index, :] = kmp_mu.T    
        new_sigma_t[index, :, :] = kmp_sigma            

    kmpPredTraj['t'] = new_time_t            
    kmpPredTraj['mu'] = new_mu_t            
    kmpPredTraj['sigma'] = new_sigma_t           

    kmp_mu = new_mu_t
    kmp_sigma = new_sigma_t  
    return kmp_mu, kmp_sigma              


def gmr_gp_mu_sigma(
    args=None,   
    demos_np=None,     
    Xt=None,    
    gmr_model=None,   
    mu_gmr=None,    
    sigma_gmr=None,      
    output_dim=2,   
    input_dim=1,   
    X_obs=None, 
    Y_obs=None     
):  
    # Test data   
    nb_data_test = Xt.shape[0]   
    Xtest, _, output_index = GPy.util.multioutput.build_XY([np.hstack((Xt, Xt)) for i in range(output_dim)])   

    X_obs_list = [np.hstack((X_obs, X_obs)) for i in range(output_dim)]     
    Y_obs_list = [Y_obs[:, i][:, None] for i in range(output_dim)]     
    # print("X_obs :", X_obs.shape, X_obs_list, "Y_obs :", Y_obs.shape, Y_obs_list)    

    X = demos_np[:, 0][:, None]      
    Y = demos_np[:, 1:]      

    # Train data for GPR   
    X_list = [np.hstack((X, X)) for i in range(output_dim)]      
    Y_list = [Y[:, i][:, None] for i in range(output_dim)]     
    # print("X :", np.hstack((X, X)).shape, "Y :", (Y[:, 0][:, None]).shape)    

    # Define GPR likelihood and kernels   
    likelihoods_list = [GPy.likelihoods.Gaussian(name="Gaussian_noise_%s" %j, variance=0.01) for j in range(output_dim)]    
    # kernel_list = [GPy.kern.RBF(1, variance=1., lengthscale=0.01) for i in range(gmr_model.nb_states)]   
    kernel_list = [GPy.kern.Matern52(1, variance=1, lengthscale=5/2) for i in range(gmr_model.nb_states)]     
    # kernel_list = [GPy.kern.Matern52(1, variance=0.1, lengthscale=5) for i in range(gmr_model.nb_states)]     
    # kernel_list = [GPy.kern.Matern52(1, variance=1, lengthscale=0.7) for i in range(gmr_model.nb_states)]  


    # Fix variance of kernels   
    for kernel in kernel_list:       
        kernel.variance.fix(1.)       
        kernel.lengthscale.constrain_bounded(0.01, 10.)      

    # Bound noise parameters    
    for likelihood in likelihoods_list:   
        likelihood.variance.constrain_bounded(0.001, 0.05)     

    # GPR model   
    K = Gmr_based_kernel(gmr_model=gmr_model, kernel_list=kernel_list)     
    mf = GmrMeanMapping(2 * input_dim + 1, 1, gmr_model)     
    
    m = GPCoregionalizedWithMeanRegression(
        X_list, Y_list,    
        kernel=K,   
        likelihoods_list=likelihoods_list,    
        mean_function=mf    
    )   

    # # Parameters optimization   
    # m.optimize('bfgs', max_iters=50, messages=True)      
    m.optimize('lbfgsb', max_iters=50, messages=True)      
    
    # # Print model parameters     
    # print(m)   

    # GPR prior (no observations)
    prior_traj = []    
    prior_mean = mf.f(Xtest)[:, 0]    
    prior_kernel = m.kern.K(Xtest)     
    for i in range(args.nb_prior_samples):    
        prior_traj_tmp = np.random.multivariate_normal(prior_mean, prior_kernel)   
        prior_traj.append(np.reshape(prior_traj_tmp, (output_dim, -1)))   

    prior_kernel_tmp = np.zeros((nb_data_test, nb_data_test, output_dim * output_dim))   
    for i in range(output_dim):   
        for j in range(output_dim):    
            prior_kernel_tmp[:, :, i * output_dim + j] = prior_kernel[i * nb_data_test:(i + 1) * nb_data_test, j * nb_data_test:(j + 1) * nb_data_test]
    
    prior_kernel_rshp = np.zeros((nb_data_test, output_dim, output_dim))   
    for i in range(nb_data_test):   
        prior_kernel_rshp[i] = np.reshape(prior_kernel_tmp[i, i, :], (output_dim, output_dim))   

    # GPR posterior -> new points observed (the training points are discarded as they are "included" in the GMM)
    m_obs = GPCoregionalizedWithMeanRegression(
        X_obs_list, Y_obs_list,   
        kernel=K,   
        likelihoods_list=likelihoods_list,   
        mean_function=mf    
    )   

    mu_posterior_tmp = m_obs.posterior_samples_f(Xtest, full_cov=True, size=args.nb_posterior_samples)   
    mu_posterior = []    
    for i in range(args.nb_posterior_samples):    
        mu_posterior.append(np.reshape(mu_posterior_tmp[:, 0, i], (output_dim, -1)))    

    # GPR prediction   
    mu_gp, sigma_gp = m_obs.predict(Xtest, full_cov=True, Y_metadata={'output_index': output_index})  
    print("mu_gp sigma_gp :", mu_gp.shape, sigma_gp.shape)      
    mu_gp_rshp = np.reshape(mu_gp, (output_dim, -1)).T      
    print("mu_gp_rshp :", mu_gp_rshp.shape)     
    
    sigma_gp_tmp = np.zeros((nb_data_test, nb_data_test, output_dim * output_dim))    
    for i in range(output_dim):    
        for j in range(output_dim):     
            sigma_gp_tmp[:, :, i * output_dim + j] = sigma_gp[i * nb_data_test:(i + 1) * nb_data_test, j * nb_data_test:(j + 1) * nb_data_test] 
    
    sigma_gp_rshp = np.zeros((nb_data_test, output_dim, output_dim))    
    for i in range(nb_data_test):    
        sigma_gp_rshp[i] = np.reshape(sigma_gp_tmp[i, i, :], (output_dim, output_dim)) * sigma_scale_2 

    print("GP model training end !!!")     
    # print("mu_posterior :", mu_posterior[0].shape)    
    return mu_gp_rshp, sigma_gp_rshp, mu_posterior  


class cps_training():     
    def __init__(self, omega_dim=None, context_dim=None, R_min=3.0, R_max=5.0, R=22.5, 
                 nb_data=200, dt=0.01, nb_samples=5, nb_states=10, 
                 input_dim=1, output_dim=2, dim=1, 
                 via_num=5, lambda_1=1, lambda_2=20, kh=20, 
                 via_var=1E-4, 
                 K=100, M=15   
                ) -> None:    
        self.context_dim = context_dim     
        self.omega_dim = omega_dim     
        self.R_min = R_min      
        self.R_max = R_max     
        self.context = np.array([0.0, 21.0, 5.0])      
        self.param = np.zeros(omega_dim)   
        self.reward = 0.0       
        self.Omega_min = np.array([0.0, 0.0])  # delat t //// beta_mu  
        self.Omega_max = np.array([1.0, 1.0])  
        self.K = K  # maximal number of iteration learning  
        self.k = 0  # 
        self.m = 0  
        self.M = M  
        self.eps = 0.01  
        self.cp = UpperPolicy(self.context_dim)   
        self.mean_list = []  
        self.std_list = []  
        self.beta_1 = 1.0    
        self.beta_2 = 1.0  

        ######################### main tasks ############
        self.Ori_R = R   
        self.ref_data = None   
        self.nb_data = nb_data     
        self.nb_samples = nb_samples  
        self.nb_states = nb_states 
        self.dt = dt   
        self.T = self.nb_data * self.dt     
        self.via_num = via_num   
        self.via_points = None  
        self.via_time = None   
        self.via_index_list = None   
        self.via_var_list = None  
        self.via_var = via_var      
        self.lambda_1 = lambda_1        
        self.lambda_2 = lambda_2             
        self.kh = kh   
        self.input_dim = input_dim      
        self.output_dim = output_dim       
        self.dim = dim     
        self.obs_info = None    
        self.main_task()     

        ############ previous data collection ############
        self.dataset = []  
        self.path_ptr = 0    
        self.mu_gmr = None   
        self.sigma_gmr = None    
        self.mu_gmm = None 
        self.gmr_model = None    
        self.mu_kmp = None    
        self.sigma_kmp = None    
        self.real_data = None    
        self.demos_np = None  
        self.mu_posterior = None  
        self.mu_gp_rshp = None 
        self.sigma_gp_rshp = None   
        self.Y_obs = None   
        self.mu_gmr_plot = None 
        self.sigma_gmr_plot = None  
        

    def main_task(self):   
        phi_range = [-1/2*np.pi, 3/2*np.pi]    
        theta_range = [8/9*np.pi, 8/9*np.pi]     
        sample_num_1 = [1, 200]     
        theta = np.linspace(theta_range[0], theta_range[1], sample_num_1[0])       
        phi = np.linspace(phi_range[0], phi_range[1], sample_num_1[1])        
        t, p = np.meshgrid(theta, phi)    
        
        r = 70     
        x = r*np.sin(t)*np.cos(p)      
        y = r*np.sin(t)*np.sin(p)     
        z = r*np.cos(t)     
        
        x = x.flatten()      
        y = y.flatten()     
        z = z.flatten()     

        ref_data = np.vstack((x, y, z))        
        self.ref_data = ref_data[:, ::-1].T    
        print("ref data shape:", self.ref_data.shape)      
        return self.ref_data   
        
    def select_context(self, M=1):   
        context_list = []   
        for m in range(M):    
            context_list.append(np.random.random(self.context_dim))   
         
        self.context = context_list[0]  
        print("current context :", self.context)   
        return context_list    

    def preference_encoding(self, real_path):       
        # previous data     
        # index_num = args.nb_samples * args.nb_data       
        # resample_index = int(real_path.shape[0]/index_num)        
        # demos = real_path[::resample_index, :][:index_num, :]        
        # print("demos :", real_path.shape, demos.shape)         
        self.real_data = real_path         
        demos = real_path         
        
        demos_t = [np.arange(self.nb_data)[:, None] for i in range(self.nb_samples)]          
        print("demos_t :", np.array(demos_t[0]).shape)       

        # Stack time and position data    
        demos_tx = [np.hstack([demos_t[i] * self.dt, demos[i * self.nb_data:(i+1) * self.nb_data, 0][:, None], demos[i*self.nb_data:(i+1)*self.nb_data, 1][:, None]]) for i in range(self.nb_samples)]  
        
        # Stack demos    
        demos_np = demos_tx[0]     
        for i in range(1, self.nb_samples):     
            demos_np = np.vstack([demos_np, demos_tx[i]])     

        self.demos_np = demos_np    

        #### gmr ####    
        self.Xt = self.dt * np.arange(self.nb_data)[:, None]       

        self.mu_gmr, self.sigma_gmr, self.gmr_model = gmr_mu_sigma(  
            demos_np=self.demos_np,     
            Xt=self.Xt,    
            nb_samples=self.nb_samples,        
            nb_states=self.nb_states,       
            input_dim=self.input_dim,    
            output_dim=self.output_dim     
        )    
        
        self.mu_gmr_plot    = cp.deepcopy(self.mu_gmr) 
        self.sigma_gmr_plot = cp.deepcopy(self.sigma_gmr)  
        self.mu_gmm = np.array(self.gmr_model.mu)[:, 1:]    
        self.sigma_gmm = np.array(self.gmr_model.sigma)[:, 1:, 1:]     
        return self.real_data     

    def generate_trajectory_from_obs(
        self, 
        via_time=None, 
        via_points=3.0, 
        via_var_list=1E-4, 
        via_index_list=5 
    ):  
        Xt = self.dt * np.arange(self.nb_data)[:, None]     

        #### kmp ####    
        self.mu_kmp, self.sigma_kmp = kmp_mu_sigma(
            Xt=Xt,   
            mu_gmr=self.mu_gmr,    
            sigma_gmr=self.sigma_gmr,            
            via_time=via_time,     
            via_index_list=via_index_list,     
            via_points=via_points,       
            via_var_list=via_var_list,      
            nb_data=self.nb_data,  
            dt=self.dt,     
            lambda_1=self.lambda_1,      
            lambda_2=self.lambda_2,            
            kh=self.kh,     
            output_dim=self.output_dim,      
            dim=self.dim          
        )   

        return self.mu_kmp, self.sigma_kmp     
        
    def trajectory_generation(self, param=None, t_s=None, F_h=None):     
        param_value = self.param * (self.Omega_max - self.Omega_min) + self.Omega_min    
        delta_t = param_value[0]     
        beta_t = param_value[1]     
        t_e = t_s + delta_t     

        start_index = int(t_s/self.T * self.nb_data)        
        end_index = int(t_e/self.T * self.nb_data)       
        # adapated_ref_data = self.ref_data[start_index:end_index, :]    

        self.via_index_list = [start_index, start_index+1, start_index+(end_index-start_index)//2, end_index-1, end_index]   
        t_v = int((start_index+end_index)/2) * self.dt  
        # print("t_v :", t_v)  
        self.via_time = [t_s, t_s + self.dt, t_v, t_e-self.dt, t_e]   
        self.via_points = np.zeros((self.via_num, 2))    
        self.via_var_list = []   

        # for via_index in self.via_index_list:    
        for index in range(self.via_num):    
            via_index = self.via_index_list[index]    
            self.via_points[index, :self.output_dim] = self.ref_data[via_index, :self.output_dim]     
            via_var = 1E-4 * np.eye(self.output_dim)      
            self.via_var_list.append(via_var)    
            if index == 2:    
                self.via_points[index, :self.output_dim] = self.via_points[index, :self.output_dim] + beta_t * F_h[via_index, :self.output_dim]  
                # via_var = 0.003 * np.eye(self.output_dim)  
                via_var = self.sigma_gmr[via_index, :, :]       
                self.via_var_list.append(via_var)        
                print("via var :\n", via_var)        

        #### gmr ####   
        # Xt = self.dt * np.arange(self.nb_data)[:, None]     
        Xt = self.dt * np.arange(start_index, end_index)[:, None]     
        # print("Xt :", Xt)  

        #### kmp ####    
        self.mu_kmp, self.sigma_kmp = kmp_mu_sigma(
            Xt=Xt,   
            mu_gmr=self.mu_gmr,    
            sigma_gmr=self.sigma_gmr,            
            via_time=self.via_time,     
            via_index_list=self.via_index_list,     
            via_points=self.via_points,       
            via_var_list=self.via_var_list,      
            nb_data=self.nb_data,  
            dt=self.dt,     
            lambda_1=self.lambda_1,      
            lambda_2=self.lambda_2,            
            kh=self.kh,     
            output_dim=self.output_dim,      
            dim=self.dim          
        )   

        print("mu_kmp:", self.mu_kmp)

        return self.mu_kmp, self.sigma_kmp     
    
    def visualization(self, save_fig=False, args=None, x_lim=None, y_lim=None):      
        plot_via_points(  
            ref_data=self.ref_data,     
            real_data=self.real_data,     
            nb_via_points=self.via_num,     
            via_points=self.via_points,     
            nb_samples=self.nb_samples,     
            mu_gmr=self.mu_gmr,     
            sigma_gmr=self.sigma_gmr,    
            gmr_model=self.gmr_model, 
            mu_kmp=self.mu_kmp,     
            sigma_kmp=self.sigma_kmp,     
            Y_obs=self.Y_obs,     
            mu_posterior=self.mu_posterior,        
            mu_gp_rshp=self.mu_gp_rshp,     
            sigma_gp_rshp=self.sigma_gp_rshp,          
            obs_center=None,      
            obs_r=None,      
            start=None,     
            end=None,     
            x_lim=x_lim,    
            y_lim=y_lim, 
            font_name="G",     
            save_fig=save_fig,    
            fig_path="./fig/"       
        )
        return 1    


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
      
    # parser.add_argument('--lambda_1', type=float, default=0.1, help='lambda_1 !!!')    
    # parser.add_argument('--lambda_2', type=float, default=10.0, help='lambda_2 !!!')    
    # parser.add_argument('--kh', type=float, default=3, help='kh !!!')    
    parser.add_argument('--lambda_1', type=float, default=1, help='lambda_1 !!!')    
    parser.add_argument('--lambda_2', type=float, default=60.0, help='lambda_2 !!!')    
    parser.add_argument('--kh', type=float, default=2.5, help='kh !!!')    

    parser.add_argument('--save_fig', type=int, default=1, help='choose index first !!!!')     
    parser.add_argument('--fig_path', type=str, default='./wrist_paper', help='choose index first !!!!')    
    parser.add_argument('--font_name', type=str, default='G', help='choose index first !!!!')  
    parser.add_argument('--folder', type=str, default='./data/wrist_demo', help='choose index first !!!!')      
	# parser.add_argument('--mode_flag', type=str, default='./data/wrist_demo', help='choose index first !!!!')       
    parser.add_argument('--game', type=int, default=0, help='choose mode first !!!!')    

    args = parser.parse_args()     

    # path_pattern  = 'triangle'  
    path_pattern  = 'rectangle'  
    
    # index_list     = [0, 3, 6, 9]    
    index_list       = [0, 1, 2, 3]   
    iteration_index  = 0    
    # distance_list  = [0.3, 0.4, 0.5, 0.6]  
    
    real_path = np.loadtxt("../data/" + path_pattern + "_kmp_2/iteration" + str(iteration_index) + ".txt", delimiter=',', skiprows=0)  
    print("data path :", real_path.shape)   
    idx = np.linspace(0, real_path.shape[0]-1, 1000, dtype=int)  
    print("idx :", idx)    
    real_pos = real_path[idx][:, :2]   
    # real_path = np.loadtxt("../data/data_" + path_pattern + "/downsample_five_" + str(iteration_index) + ".txt", delimiter=',', skiprows=0)  
    # # real_path = real_path * 100 - np.array([20.0, 0.0])  
    path_ref  = np.loadtxt("../data/data_" + path_pattern + "/reference_0.6.txt", delimiter=',', skiprows=0)  
    
    ################################################################
    # for regression 
    ################################################################
    
    
    # print("data path :", path_ref.shape)   
    # # path_ref  = np.loadtxt("../data/data_" + path_pattern + "/reference_" + str(distance_list[3]) + ".txt", delimiter=',', skiprows=0)  
    # # print("data path :", path_ref.shape)   
    # real_path_patient  = np.loadtxt("../data/data_figure_1/patient_data.txt", delimiter=',', skiprows=0)[:, :2]  
    # real_path_therapist  = np.loadtxt("../data/data_figure_1/therapist_data.txt", delimiter=',', skiprows=0)[:, :2]   
    
    # idx = np.linspace(0, real_path_patient.shape[0]-1, 1000, dtype=int)
    # downsampled_path_patient = real_path_patient[idx]
    # downsampled_path_therapist = real_path_therapist[idx] 
    # print(real_path_patient.shape, real_path_therapist.shape)   
    # ##############################################################
    # # real_path = np.loadtxt("../data/data_" + path_pattern + "/MovingData_" + str(distance_list[iteration_index]) + ".txt", delimiter=',', skiprows=0)  
    # # print("data path :", real_path.shape)   
    # # path_ref  = np.loadtxt("../data/data_" + path_pattern + "/reference_" + str(distance_list[iteration_index]) + ".txt", delimiter=',', skiprows=0)  
    # # print("data path :", path_ref.shape)  
     
    # # force_path = np.loadtxt("../data/data_force/data_" + path_pattern + "/force_" + str(distance_list[iteration_index]) + "_" + path_pattern + ".txt", delimiter=',', skiprows=0)[::10, :] 
    # # plot_force_episode(
    # #     force_data=force_path,   
    # #     T_s       =0.001, 
    # #     fig_name  ="episodic_force_" + path_pattern + "_" + str(iteration_index)
    # # )   
    # # print("data path :", force_path.shape)    
    
    # # impedance_path = np.loadtxt("../data/impedance_force/forward2.txt", delimiter=',', skiprows=0)[::10, :]
    # # print(impedance_path.shape) 
    
    # # plot_velocity_episode(
    # #     force_data=impedance_path[:, 4:6],  
    # #     T_s       =0.001,
    # #     fig_name  ='episode_pos'
    # # )
    
    # ####################################################
    # cps_obs = cps_training(
    #     omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,  
    #     nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim, dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states, 
    #     via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2, kh=args.kh
    # )   
    # cps_obs.preference_encoding(downsampled_path_patient)    
    
    # via_num = 4  
    # mid_point_list = [[0.35, 0.0164]] 
    # mid_index = 149 
    # via_index_list = [0, 100, mid_index, 199]      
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
    
    # cps_obs.generate_trajectory_from_obs(
    #     via_time=via_time, 
    #     via_points=via_points, 
    #     via_var_list=via_var_list, 
    #     via_index_list=via_index_list
    # )   
    
    # # print(cps_obs.mu_gmr) 
    # plot_figure_1_b(    
    #     ref_data=path_ref,     
    #     real_data_patient=downsampled_path_patient,   
    #     real_data_therapist=downsampled_path_therapist,     
    #     nb_via_points=via_num,   
    #     via_points=via_points, 
    #     via_index_list=None,   
    #     nb_samples=None,   
    #     mu_gmr=cps_obs.mu_gmr,   
    #     mu_kmp=cps_obs.mu_kmp,   
    #     sigma_gmr=cps_obs.sigma_gmr,       
    #     sigma_kmp=None,       
    #     gmr_model=None,    
    #     Y_obs=None,   
    #     mu_posterior=None,   
    #     mu_gp_rshp=None,    
    #     sigma_gp_rshp=None,    
    #     obs_center=None,     
    #     obs_r=None,     
    #     start=None,  
    #     end=None,   
    #     x_lim=X_LIM,   
    #     y_lim=Y_LIM,  
    #     y_label='Y[mm]', 
    #     x_label='X[mm]',
    #     font_name='G',    
    #     save_fig=None,    
    #     fig_path='../data/figures', 
    #     fig_name='figure_1_b'    
    # )
    # ##############################################################
    
    cps_obs = cps_training(
        omega_dim=args.Omega_dim, context_dim=args.context_dim, R_min=3.0, R_max=5.0, R=22.5,  
        nb_data=args.nb_data, dt=args.dt, input_dim=args.input_dim, output_dim=args.output_dim, dim=args.dim, nb_samples=args.nb_samples, nb_states=args.nb_states, 
        via_num=args.via_num, lambda_1=args.lambda_1, lambda_2=args.lambda_2, kh=args.kh
    )   
    cps_obs.preference_encoding(real_pos)     
    
    ########################## for triangle ###################### 
    # via_num = 4  
    # # print(path_ref[149, :]) 
    # mid_point_list = [[0.63, 0.00]]   # index 6  
    # # mid_point_list = [[0.50, 0.0]]   # index 3  
    # # mid_point_list = [[35, 1.64]]  # index 0 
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
    
    ########################## for rectangle #####################
    # via_num = 5  
    # mid_point_list = [[0.35, 0.0164]] 
    # # mid_point_list = [[35, 1.64]] 
    # # mid_index = 149 
    # # via_index_list = [0, 80, 110, 180, 199]  # interation 0; 
    # # via_index_list = [0, 80, 130, 170, 199]  # interation 1; 
    # via_index_list = [0, 35, 100, 135, 199]  # interation 6; 
    # # via_index_list = [0, 80, 110, 180, 199]  # interation 3;       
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
        
    #     if index == 3 or index == 2:    
    #         # via_points[index, :cps_obs.output_dim] = mid_point_list[0]  
    #         via_var = 0.00001 * np.eye(cps_obs.output_dim)  
    #         # via_var = cps_obs.sigma_gmr[via_index, :, :]       
    #         via_var_list.append(via_var)        
    #         print("via var :\n", via_var)     
    
    # # # interation 0; 
    # # via_points[1, :cps_obs.output_dim] = [0.2, 0.2] 
    # # via_points[2, :cps_obs.output_dim] = [0.39, 0.2] 
    # # via_points[3, :cps_obs.output_dim] = [0.39, -0.2]   
    
    # # # interation 3; 
    # # via_points[1, :cps_obs.output_dim] = [0.2, 0.2] 
    # # via_points[2, :cps_obs.output_dim] = [0.45, 0.18] 
    # # via_points[3, :cps_obs.output_dim] = [0.45, -0.18]   
    
    # # # # interation 6; 
    # # via_points[1, :cps_obs.output_dim] = [0.2, 0.2]  
    # # via_points[2, :cps_obs.output_dim] = [0.55, 0.2]  
    # # via_points[3, :cps_obs.output_dim] = [0.55, -0.2]   
    
    # via_points[1, :cps_obs.output_dim] = [0.2, 0.2]  
    # via_points[2, :cps_obs.output_dim] = [0.65, 0.2]  
    # via_points[3, :cps_obs.output_dim] = [0.65, -0.2]   
    
    # # via_num = 1  
    # # # mid_point_list = [[15, 1.64]]   
    # # mid_point_list = [[0.35, 0.0164]] 
    # # mid_index = 150
    # # via_index_list = [mid_index]      

    # # # via_time = [t_s, t_s + cps_training.dt, t_v, t_e-cps_training.dt, t_e]   
    
    # # via_time = np.array(via_index_list)/cps_obs.nb_data * cps_obs.T   
    # # print("via_time :", via_time)    
    # # via_points = np.zeros((via_num, 2))   
    # # via_points[0, :cps_obs.output_dim] = mid_point_list[0]   
    # # via_var = 1E-5 * np.eye(cps_obs.output_dim)   
    # # via_var_list = []     
    # # via_var_list.append(via_var)       

    # ####################### kmp #######################
    # cps_obs.generate_trajectory_from_obs(
    #     via_time=via_time, 
    #     via_points=via_points, 
    #     via_var_list=via_var_list, 
    #     via_index_list=via_index_list
    # )   
    
    # fig_name = path_pattern + '_' + str(iteration_index)    
    # plot_via_points(
    #     ref_data=path_ref,       
    #     real_data=real_pos,    
    #     nb_via_points=via_num,        
    #     via_points=via_points,   
    #     via_index_list=via_index_list,       
    #     nb_samples=args.nb_samples,    
    #     mu_gmr=cps_obs.mu_gmr_plot,    
    #     mu_kmp=cps_obs.mu_kmp,      
    #     sigma_gmr=cps_obs.sigma_gmr_plot,         
    #     sigma_kmp=cps_obs.sigma_kmp,         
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
    
    fig_name = path_pattern + '_' + str(iteration_index)    
    plot_via_points(
        ref_data=path_ref,       
        real_data=real_pos,    
        nb_via_points=None,           
        via_points=None,     
        via_index_list=None,        
        nb_samples=args.nb_samples,    
        mu_gmr=cps_obs.mu_gmr_plot,    
        mu_kmp=None,       
        sigma_gmr=cps_obs.sigma_gmr_plot,         
        sigma_kmp=None,         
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
    
    ############################################################
    # plot_via_points(
    #     ref_data=path_ref,       
    #     real_data=real_path,   
    #     nb_via_points=via_num,     
    #     via_points=np.array(via_points),  
    #     via_index_list=via_index_list,       
    #     nb_samples=args.nb_samples,    
    #     mu_gmr=cps_obs.mu_gmr,    
    #     mu_kmp=None,     
    #     sigma_gmr=cps_obs.sigma_gmr,        
    #     sigma_kmp=cps_obs.sigma_kmp,       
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
    #     x_label='x[m]', 
    #     y_label='y[m]',   
    #     save_fig=True,    
    #     fig_path='../data/figures', 
    #     fig_name=fig_name      
    # )   
    
    # plot_via_points(
    #     ref_data=path_ref,       
    #     real_data=real_path,   
    #     nb_via_points=via_num,     
    #     via_points=np.array(via_points),  
    #     via_index_list=via_index_list,       
    #     nb_samples=3,   
    #     mu_gmr=None,    
    #     mu_kmp=None,      
    #     sigma_gmr=cps_obs.sigma_gmr,        
    #     sigma_kmp=cps_obs.sigma_kmp,       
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
    #     x_label='x[m]', 
    #     y_label='y[m]',   
    #     save_fig=True,    
    #     fig_path='../data/figures', 
    #     fig_name=fig_name      
    # )           

    # # # learning_parameters = {'batch_size': 64, 'state_dim': 11, 'action_dim': 5, "output_dim": 1, "num_hiddens": 180, "num_layers": 3}   
    # # N_I = 40    
    # # start_index = 80       
    # # t_s = start_index * args.dt     
    # # inter_force = np.tile(np.array([0, -1, 1]), (args.nb_data, 1))      
    # # cps_obs.trajectory_generation(param=np.array([0.4, 12.2]), t_s=t_s, F_h=inter_force)       
    # # # cps_obs.select_context()    
    # # cps_obs.visualization()    