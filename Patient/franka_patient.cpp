//
// @brief: 开源 JSON 解析库
// @copyright: Copyright 2018 Google Inc
// @license: GPL
// @birth: created by Jimmy Hou on 2023-08-09   
// @version: V1.1.1  
// @revision: last revised by Jimmy Hou on 2023-08-09  
//
#include <iostream>     
#include <array>   
#include <csignal>   
#include <thread>  
#include <mutex>
#include <atomic> 

#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netdb.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <string.h>
#include <stdio.h>
#include <zmq.hpp>  

#include <franka/duration.h>   
#include <franka/exception.h>    
#include <franka/model.h>    
#include <franka/robot.h>   
#include <franka/gripper.h>   

#include <Eigen/Dense>  
#include <Eigen/Core>  

using namespace std;    
using namespace Eigen;   


#include <examples_common.h>    
#include <pybind11/pybind11.h>    
#include <pybind11/numpy.h>      
#include <pybind11/eigen.h>      


namespace py = pybind11;       
 
int run_on = 1;    

#define SERVER_PORT 50007 


void  
sigint_q_step(int dummy)
{
    if(run_on == 1) 
        run_on = 0;   
}  

static zmq::context_t zmq_ctx(1);

static zmq::socket_t sub_socket(zmq_ctx, zmq::socket_type::sub);
static zmq::socket_t pub_socket(zmq_ctx, zmq::socket_type::pub);

static std::atomic<bool> zmq_running{false};

// Receive data
static Eigen::VectorXd recv_data = Eigen::VectorXd::Zero(7);
static std::mutex recv_mutex;

// Wait for sending
static Eigen::VectorXd send_data = Eigen::VectorXd::Zero(7);
static std::mutex send_mutex;

// ========== SUB ==========
void init_zmq_sub(const std::string& address) {
    sub_socket.setsockopt(ZMQ_RCVHWM,1);
    sub_socket.connect(address);
    sub_socket.set(zmq::sockopt::subscribe, "");
    sub_socket.set(zmq::sockopt::rcvtimeo, 10); 
}

// ========== PUB ==========
void init_zmq_pub(const std::string& address) {
    pub_socket.setsockopt(ZMQ_SNDHWM,1);
    pub_socket.bind(address);
    pub_socket.set(zmq::sockopt::linger, 0);
}

// ========== Receive ==========
void recv_thread_func() {
    while (zmq_running) {
        zmq::message_t msg;
        bool got_new = false;

        while (true) {
            auto res = sub_socket.recv(msg, zmq::recv_flags::dontwait);
            if (!res) break; 

            if (msg.size() == 7 * sizeof(double)) {
                const double* pdata = reinterpret_cast<const double*>(msg.data());
                Eigen::VectorXd tmp = Eigen::Map<const Eigen::VectorXd>(pdata, 7);

                {
                    std::lock_guard<std::mutex> lock(recv_mutex);
                    recv_data = tmp;  
                }
                got_new = true;
            }
        }

        if (!got_new) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

// ========== Sending ==========
void send_thread_func() {
    while (zmq_running) {
        Eigen::VectorXd tmp(7);
        {
            std::lock_guard<std::mutex> lock(send_mutex);
            tmp = send_data; 
        }

        zmq::message_t msg(tmp.size() * sizeof(double));
        memcpy(msg.data(), tmp.data(), msg.size());

        try {
            pub_socket.send(msg, zmq::send_flags::dontwait);
        } catch (const zmq::error_t& e) {
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// ========== API：get receive data ==========
Eigen::VectorXd get_latest_recv() {
    std::lock_guard<std::mutex> lock(recv_mutex);
    return recv_data;
}

// ========== API：update data to send ==========
void update_send_data(const Eigen::VectorXd& data) {
    std::lock_guard<std::mutex> lock(send_mutex);
    send_data = data;
}

// ========== start and stop ==========
static std::thread recv_thread;
static std::thread send_thread;

void start_zmq() {
    zmq_running = true;
    recv_thread = std::thread(recv_thread_func);
    send_thread = std::thread(send_thread_func);
}

void stop_zmq() {
    std::cout << "Stopping ZMQ..." << std::endl;
    zmq_running = false;
    if (recv_thread.joinable()) recv_thread.join();
    if (send_thread.joinable()) send_thread.join();
    try { sub_socket.close(); } catch (...) {}
    try { pub_socket.close(); } catch (...) {}
    // sub_socket.close();
    // pub_socket.close();
    // zmq_ctx.close();
    std::cout << "ZMQ stopped." << std::endl;
}


class FrankaPatient{
public:    
    FrankaPatient(
        double input_translation_stiffness,       
        double input_rotation_stiffness,
        double input_null_space_stiffness    
    ) : robot("192.168.3.101"), model(robot.loadModel())  // Change to robot’s real IP
    {
        // franka::Gripper gripper("172.16.0.2");       
        // model(robot.loadModel());      
        // setDefaultBehavior(robot);    
        printf("New Connection Robot !!!\n");    
        //////////////////////////////////////////////////
         
        state_t = robot.readOnce();    
        robot_state = Eigen::MatrixXd::Zero(2, 4);       
        robot_joint_state = Eigen::MatrixXd::Zero(3, 7);          

        // equilibrium point is the initial position
        Eigen::Affine3d current_transform(Eigen::Matrix4d::Map(state_t.O_T_EE.data()));    
        Eigen::Vector3d current_position(current_transform.translation());     
        Eigen::Quaterniond current_orientation(current_transform.rotation());    

        // current joint position and joint velocity     
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> q(state_t.q.data());       
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq(state_t.dq.data());       
        Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian(jacobian_array.data());           
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> ext_tau(state_t.tau_ext_hat_filtered.data());    
        
        robot_joint_state.row(0) = q.transpose();    
        robot_joint_state.row(1) = dq.transpose();    
        robot_joint_state.row(2) = ext_tau.transpose();      

        // translational_stiffness = input_translation_stiffness;     
        // rotational_stiffness = input_rotation_stiffness;    
        // nullspace_stiffness_ = input_null_space_stiffness;     

        // stiffness.setZero();    
        // stiffness.topLeftCorner(3, 3) << translational_stiffness * Eigen::MatrixXd::Identity(3, 3);    
        // stiffness.bottomRightCorner(3, 3) << rotational_stiffness * Eigen::MatrixXd::Identity(3, 3);     

        // damping.setZero();   
        // damping.topLeftCorner(3, 3) << 1.0/2 * sqrt(translational_stiffness) * Eigen::MatrixXd::Identity(3, 3);    
        // damping.bottomRightCorner(3, 3) << 1.0/2 * sqrt(rotational_stiffness) * Eigen::MatrixXd::Identity(3, 3);     

        robot_state.row(0).head(3) = current_position;   
        robot_state.row(1) = current_orientation.coeffs(); 
        // cout << "current position :" << current_position << endl;   
        // cout << "current orientation :" << current_orientation.coeffs() << endl;  
        cout << "current position :" << robot_state.row(0) << endl;   

        init_zmq_sub("tcp://10.157.174.112:6001");
        init_zmq_pub("tcp://*:6002");

        start_zmq();

    }   

    ///////////////////// functions ////////////////////
    std::tuple<MatrixXd, MatrixXd> get_current_state()      
    {      
        try {
            // franka::Robot robot("172.16.0.2");     
            // franka::Gripper gripper("172.16.0.2");      
            // franka::Model model(robot.loadModel());      
            
            // Check for the maximum grasping width.    
            // franka::GripperState gripper_state = gripper.readOnce();    
            // franka::RobotState current_state = robot.readOnce();   
            
            state_t = robot.readOnce();        

            // equilibrium point is the initial position
            Eigen::Affine3d current_transform(Eigen::Matrix4d::Map(state_t.O_T_EE.data()));    
            Eigen::Vector3d current_position(current_transform.translation());     
            Eigen::Quaterniond current_orientation(current_transform.rotation());     

            // jacobian maxtrix    
            jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, state_t);   

            // initial pose    
            // std::array<double, 16> current_pose;             
            current_pose = state_t.O_T_EE_c;         
            // cout << "current Pose :" << current_pose << endl;      

            // current joint position and joint velocity     
            Eigen::Map<const Eigen::Matrix<double, 7, 1>> q(state_t.q.data());       
            Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq(state_t.dq.data());       
            Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian(jacobian_array.data());           
            Eigen::Map<const Eigen::Matrix<double, 7, 1>> ext_tau(state_t.tau_ext_hat_filtered.data());       

            // Eigen::MatrixXd d_ee(6, 1);    
            d_ee = jacobian * dq;    

            //////////// ee_force ////////////////

            robot_state.row(0).head(3) = current_position;   
            robot_state.row(1) = current_orientation.coeffs();    

            robot_joint_state.row(0) = q;  
            robot_joint_state.row(1) = dq;    
            robot_joint_state.row(2) = ext_tau;        

            // cout << "Current Joint Position :\n" << q << endl;     
            // // cout << "Current Joint Velocity :\n" << dq << endl;     
            // // cout << "Current Joint Torque :\n" << ext_tau << endl;     
            // cout << "Current EE Orientation :\n" << current_orientation.coeffs() << endl;      
            // cout << "gripper width :\n" << gripper_state.width << "\n" << "max width :\n" << gripper_state.max_width << endl;   
            // cout << "Current EE Position :\n" << current_position << endl;     
            // cout << "Done." << std::endl;     

            // cout << "Current EE Position :\n" << initial_position << endl;      
            // cout << "Current Joint Position :\n" << q << endl;     
            // cout << "Current Joint Velocity :\n" << dq << endl;     
            // cout << "Current Joint Torque :\n" << ext_tau << endl;     
            // cout << "Current EE Orientation :\n" << initial_orientation.coeffs() << endl;      
            // cout << "Done." << std::endl;     
            // cout << "Position_d :" << position_d << endl;   

        } catch (franka::Exception const& e){
            std::cout << e.what() << std::endl;    
            return std::make_tuple(robot_state, robot_joint_state);      
        }   

        return std::make_tuple(robot_state, robot_joint_state);   
    }   


    std::tuple<MatrixXd, MatrixXd> move_to_target(
        Eigen::VectorXd home_joint_state,      
        double speed_factor      
    )   
    {   
        send_data.setZero();
        Eigen::VectorXd zmq_data = Eigen::VectorXd::Zero(7);
        try {   
            std::array<double, 7> q_goal;   

            for (int64_t i = 0; i < 7; i++) {
                q_goal[i] = home_joint_state(i);     
            }   

            // set collision behavior
            robot.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}});    

            MotionGenerator motion_generator(speed_factor , q_goal);    

            // std::cin.ignore();   
            robot.control(motion_generator);     
            std::cout << "Moving finished" << std::endl;    

            std::tie(robot_state, robot_joint_state) = get_current_state();

            // update_send_data(zmq_data);
  

        } catch (franka::Exception const& e){
            std::cout << e.what() << std::endl;    
            return std::make_tuple(robot_state, robot_joint_state);    
        }   
        return std::make_tuple(robot_state, robot_joint_state);       
    }   


    MatrixXd move_collect(            
        MatrixXd target_position_list,
        MatrixXd desire_position_list

    )   
    {   
        N = target_position_list.rows();
        // N = desire_position_list.rows();
        Eigen::MatrixXd collect_data(N,11);      
        collect_data.setZero();
        const double translational_stiffness{1000.0};
        const double rotational_stiffness{50.0};
        Eigen::MatrixXd stiffness(6, 6), damping(6, 6);
        stiffness.setZero();
        stiffness.topLeftCorner(3, 3) << translational_stiffness * Eigen::MatrixXd::Identity(3, 3);
        stiffness.bottomRightCorner(3, 3) << rotational_stiffness * Eigen::MatrixXd::Identity(3, 3);
        damping.setZero();
        damping.topLeftCorner(3, 3) << 1.8 * sqrt(translational_stiffness) *
                                        Eigen::MatrixXd::Identity(3, 3);
        damping.bottomRightCorner(3, 3) << 1.8 * sqrt(rotational_stiffness) *
                                            Eigen::MatrixXd::Identity(3, 3);
        
        stiffness(0,0) =200;
        stiffness(1,1) =200;
        damping(0,0) =10;
        damping(1,1) =10;

        zmq_running = true;
        recv_data.setZero();
        send_data.setZero();

        double time_therapist = 0;

        try {
            // franka::Robot robot("172.16.0.2");    
            setDefaultBehavior(robot);      

            size_t count = 0;     
            double time = 0.0;        

            state_t = robot.readOnce();   

            // equilibrium point is the initial position   
            Eigen::Affine3d current_transform(Eigen::Matrix4d::Map(state_t.O_T_EE.data()));      
            Eigen::Vector3d current_position(current_transform.translation());      
            Eigen::Quaterniond current_orientation(current_transform.rotation());      

            Eigen::Vector3d position_d = current_position;          
            Eigen::Quaterniond orientation_d = current_orientation;          
            franka::Torques zero_torques{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};   

            Eigen::VectorXd zmq_data = Eigen::VectorXd::Zero(7);      

            Eigen::MatrixXd jacobian_transpose_pinv(6, 7);      
            jacobian_transpose_pinv.setZero();      
            Eigen::MatrixXd Null_mat;      
            Eigen::VectorXd null_vect(7);      
            null_vect.setZero();     

            Eigen::Matrix<double, 7, 1> q_d_nullspace_;     
            // set initial state   
            q_d_nullspace_ << 0, -3.1415/4, 0, -3 * 3.1415/4, 0, 3.1415/2, 3.1415/4;    

            Eigen::VectorXd tau_nullspace(7), tau_joint_limit(7);    
            tau_nullspace.setZero();     
            tau_joint_limit.setZero();     

            // set collision behavior
            robot.setCollisionBehavior({{1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0}},
                                        {{1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0}},
                                        {{1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0}},
                                        {{1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0}});   
   

            void (*sig_h)(int) = sigint_q_step;       

            int index = 0;    
            int clear = 0;
            const std::array< double, 3> gravity_earth = { {0., 0., -9.81}};    
            //////////////////////////////////////////////////////////
            // define callback for the torque control loop  
            ////////////////////////////////////////////////////////// 
            std::function<franka::Torques(const franka::RobotState&, franka::Duration)>    
                impedance_control_callback = [&](const franka::RobotState& robot_state,
                                                    franka::Duration period) -> franka::Torques {



                time += period.toSec();    
                // cout << "Time :" << time << endl;   /////////  0.001s  /////////

                // get state variables    
                std::array<double, 7> gravity_array = model.gravity(robot_state);     
                std::array<double, 7> coriolis_array = model.coriolis(robot_state);   
                std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state); 
                std::array<double, 49> mass_array = model.mass(robot_state);

                // convert to Eigen     
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> gravity(gravity_array.data());    
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> coriolis(coriolis_array.data());    
                Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian(jacobian_array.data());
                Eigen::Map<const Eigen::Matrix<double, 7, 7>> Mass(mass_array.data());    
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> q(robot_state.q.data());    
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq(robot_state.dq.data());     
                Eigen::Affine3d transform(Eigen::Matrix4d::Map(robot_state.O_T_EE.data()));     
                Eigen::Vector3d position(transform.translation());       
                Eigen::Quaterniond orientation(transform.rotation());       

                // tau 
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_J_d(robot_state.tau_J_d.data());  
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> ext_tau(robot_state.tau_ext_hat_filtered.data());     
                Eigen::Map<const Eigen::Matrix<double, 6, 1>> ee_f(robot_state.O_F_ext_hat_K.data()); 

                /////////////////////////////////////////////////////////////////
                int safe_index = std::min(index, N-1);
                ////////////////////////////////////////////////////////////
          
                position_d << target_position_list.row(safe_index)(0),
                            target_position_list.row(safe_index)(1),
                            target_position_list.row(safe_index)(2);
               
                error.head(3) << position - position_d;  

                // orientation error
                // "difference" quaternion   
                if (orientation_d.coeffs().dot(orientation.coeffs()) < 0.0) 
                {
                    orientation.coeffs() << -orientation.coeffs();   
                }   

                // "difference" quaternion   
                Eigen::Quaterniond error_quaternion(orientation.inverse() * orientation_d);      
                error.tail(3) << error_quaternion.x(), error_quaternion.y(), error_quaternion.z();    

                // Transform to base frame   
                error.tail(3) << -transform.rotation() * error.tail(3);         
                 
                // compute control   
                Eigen::VectorXd tau_task(7), tau_d(7);        
                
                signal(SIGINT, sig_h);     

                /////////////// ZMQ //////////////////////
                
                Eigen::VectorXd recv_data= get_latest_recv();


                if(index >= N+90 && index <= N+93 )          
                {   
                    clear = 1;
                }
                else{
                    clear = 0;
                }
                
                zmq_data(0) = position(0);
                zmq_data(1) = position(1);
                zmq_data(2) = desire_position_list.row(safe_index)(0);
                zmq_data(3) = desire_position_list.row(safe_index)(1);
                zmq_data(4) = clear;
                zmq_data(5) = recv_data(0);
                zmq_data(6) = recv_data(1);

                update_send_data(zmq_data);
                ///////////////////////////////////////////////////////////// 

                tau_task = jacobian.transpose() * (-stiffness * error - damping * (jacobian * dq));
                
                // ########## NULL space ##############
                Eigen::MatrixXd Mass_C = (jacobian * Mass.inverse() * jacobian.transpose()).inverse();
                Eigen::MatrixXd Nullspace = Eigen::MatrixXd::Identity(7, 7) - Mass.inverse() * jacobian.transpose() * Mass_C * jacobian; 
            
                tau_d << tau_task + 1.0 * Nullspace.transpose() * (q_d_nullspace_ - q);
                tau_d << saturateTorqueRate(tau_d, tau_J_d);

                Eigen::VectorXd vel = jacobian * dq;

                // Output
                if(index<N){
                    collect_data.row(index).head(3) = position;
                    collect_data.row(index).segment(3,3) = ee_f.head(3);
                    collect_data.row(index).segment(6,3) = vel.head(3);
                    collect_data.row(index).segment(9,2) = recv_data.head(2);
                    
                }

                /////////////////// output torque /////////////////////
                std::array<double, 7> tau_d_array{};    
                Eigen::VectorXd::Map(&tau_d_array[0], 7) = tau_d;       

                ////////////////////////////////////////////////
                index = index + 1;    

                franka::Torques cmd{tau_d_array};     

                if(run_on == 0)    
                {
                    std::cout << std::endl << "Finished motion by the user !!!" << std::endl;   
                    return franka::MotionFinished(cmd);   
                }    

                if(index >= N+100)          
                {   
                    clear = 0;
                    std::cout << std::endl << "Collection Finished" << std::endl;   
                    return franka::MotionFinished(cmd);  
                }
                
                return cmd;
                     
        };   
            robot.control(impedance_control_callback); 
            robot.automaticErrorRecovery();   
        } catch (franka::Exception const& e) {
            std::cout << e.what() << std::endl;   
            return collect_data;
        }

        robot.automaticErrorRecovery();
        return collect_data;
    }

    MatrixXd zero_force(            
        // MatrixXd target_position_list,
        MatrixXd desire_position_list

    )   
    {   
        // N = target_position_list.rows();
        N = desire_position_list.rows();
        Eigen::MatrixXd collect_data(N,11);      
        collect_data.setZero();
        const double translational_stiffness{1000.0};
        const double rotational_stiffness{50.0};
        Eigen::MatrixXd stiffness(6, 6), damping(6, 6);
        stiffness.setZero();
        stiffness.topLeftCorner(3, 3) << translational_stiffness * Eigen::MatrixXd::Identity(3, 3);
        stiffness.bottomRightCorner(3, 3) << rotational_stiffness * Eigen::MatrixXd::Identity(3, 3);
        damping.setZero();
        damping.topLeftCorner(3, 3) << 1.8 * sqrt(translational_stiffness) *
                                        Eigen::MatrixXd::Identity(3, 3);
        damping.bottomRightCorner(3, 3) << 1.8 * sqrt(rotational_stiffness) *
                                            Eigen::MatrixXd::Identity(3, 3);
        
        stiffness(0,0) =0;
        stiffness(1,1) =0;
        damping(0,0) =10;
        damping(1,1) =10;

        zmq_running = true;
        recv_data.setZero();
        send_data.setZero();

        double time_therapist = 0;

        try { 
            setDefaultBehavior(robot);      

            size_t count = 0;     
            double time = 0.0;        

            state_t = robot.readOnce();   

            // equilibrium point is the initial position   
            Eigen::Affine3d current_transform(Eigen::Matrix4d::Map(state_t.O_T_EE.data()));      
            Eigen::Vector3d current_position(current_transform.translation());      
            Eigen::Quaterniond current_orientation(current_transform.rotation());      

            Eigen::Vector3d position_d = current_position;          
            Eigen::Quaterniond orientation_d = current_orientation;          
            franka::Torques zero_torques{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};   

            Eigen::VectorXd zmq_data = Eigen::VectorXd::Zero(7);      

            Eigen::MatrixXd jacobian_transpose_pinv(6, 7);      
            jacobian_transpose_pinv.setZero();      
            Eigen::MatrixXd Null_mat;      
            Eigen::VectorXd null_vect(7);      
            null_vect.setZero();     

            Eigen::Matrix<double, 7, 1> q_d_nullspace_;     
            // set initial state   
            q_d_nullspace_ << 0, -3.1415/4, 0, -3 * 3.1415/4, 0, 3.1415/2, 3.1415/4;    

            Eigen::VectorXd tau_nullspace(7), tau_joint_limit(7);    
            tau_nullspace.setZero();     
            tau_joint_limit.setZero();     

            // set collision behavior
            robot.setCollisionBehavior({{1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0}},
                                        {{1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0}},
                                        {{1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0}},
                                        {{1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0}});   

            // Eigen::MatrixXd ee_f(6, 1);    

            void (*sig_h)(int) = sigint_q_step;       

            int index = 0;    
            int clear = 0;
            const std::array< double, 3> gravity_earth = { {0., 0., -9.81}};    
            //////////////////////////////////////////////////////////
            // define callback for the torque control loop  
            ////////////////////////////////////////////////////////// 
            std::function<franka::Torques(const franka::RobotState&, franka::Duration)>    
                impedance_control_callback = [&](const franka::RobotState& robot_state,
                                                    franka::Duration period) -> franka::Torques {



                time += period.toSec();    
                // cout << "Time :" << time << endl;   /////////  0.001s  /////////

                // get state variables    
                std::array<double, 7> gravity_array = model.gravity(robot_state);     
                std::array<double, 7> coriolis_array = model.coriolis(robot_state);   
                std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state); 
                std::array<double, 49> mass_array = model.mass(robot_state);

                // convert to Eigen     
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> gravity(gravity_array.data());    
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> coriolis(coriolis_array.data());    
                Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian(jacobian_array.data());
                Eigen::Map<const Eigen::Matrix<double, 7, 7>> Mass(mass_array.data());    
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> q(robot_state.q.data());    
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq(robot_state.dq.data());     
                Eigen::Affine3d transform(Eigen::Matrix4d::Map(robot_state.O_T_EE.data()));     
                Eigen::Vector3d position(transform.translation());       
                Eigen::Quaterniond orientation(transform.rotation());       

                // tau 
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_J_d(robot_state.tau_J_d.data());  
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> ext_tau(robot_state.tau_ext_hat_filtered.data());     
                Eigen::Map<const Eigen::Matrix<double, 6, 1>> ee_f(robot_state.O_F_ext_hat_K.data()); 

                /////////////////////////////////////////////////////////////////
                int safe_index = std::min(index, N-1);
                ////////////////////////////////////////////////////////////

                Eigen::Matrix<double, 6, 1> error;     
                error.head(3) << position - position_d;  

                // orientation error
                // "difference" quaternion   
                if (orientation_d.coeffs().dot(orientation.coeffs()) < 0.0) 
                {
                    orientation.coeffs() << -orientation.coeffs();   
                }   

                // "difference" quaternion   
                Eigen::Quaterniond error_quaternion(orientation.inverse() * orientation_d);      
                error.tail(3) << error_quaternion.x(), error_quaternion.y(), error_quaternion.z();    

                // Transform to base frame   
                error.tail(3) << -transform.rotation() * error.tail(3);         
                 
                // compute control   
                Eigen::VectorXd tau_task(7), tau_d(7);        
                
                signal(SIGINT, sig_h);     

                /////////////// ZMQ //////////////////////
                
                Eigen::VectorXd recv_data= get_latest_recv();
                
                zmq_data(0) = position(0);
                zmq_data(1) = position(1);
                zmq_data(2) = desire_position_list.row(safe_index)(0);
                zmq_data(3) = desire_position_list.row(safe_index)(1);
                zmq_data(4) = clear;
                zmq_data(5) = recv_data(0);
                zmq_data(6) = recv_data(1);

                update_send_data(zmq_data);
                ///////////////////////////////////////////////////////////// 

                Eigen::VectorXd f_back(6);
                f_back.setZero();

                if (recv_data.isZero()) { 
                    tau_task = jacobian.transpose() * (-stiffness * error - damping * (jacobian * dq));
                }
                else if (time_therapist == recv_data(2)) {
                    tau_task = jacobian.transpose() * (-stiffness * error - damping * (jacobian * dq));
                } 
                else{
                    double fx = 0.8 * recv_data(0);
                    double fy = 0.8 * recv_data(1);
                    f_back << fx, fy, 0, 0, 0, 0;
                    tau_task = -jacobian.transpose() * f_back + jacobian.transpose() * (-stiffness * error - damping * (jacobian * dq));
                }

                time_therapist = recv_data(2);

                // ##########NULL space ##############
                Eigen::MatrixXd Mass_C = (jacobian * Mass.inverse() * jacobian.transpose()).inverse();
                Eigen::MatrixXd Nullspace = Eigen::MatrixXd::Identity(7, 7) - Mass.inverse() * jacobian.transpose() * Mass_C * jacobian; 
            
                tau_d << tau_task + 1.0 * Nullspace.transpose() * (q_d_nullspace_ - q);
                tau_d << saturateTorqueRate(tau_d, tau_J_d);

                Eigen::VectorXd vel = jacobian * dq;

                // Output
                if(index<N){
                    collect_data.row(index).head(3) = position;
                    collect_data.row(index).segment(3,3) = ee_f.head(3);
                    collect_data.row(index).segment(6,3) = vel.head(3);            
                }
                


                /////////////////// output torque /////////////////////
                std::array<double, 7> tau_d_array{};    
                Eigen::VectorXd::Map(&tau_d_array[0], 7) = tau_d;       

                ////////////////////////////////////////////////
                index = index + 1;    

                franka::Torques cmd{tau_d_array};     

                if(run_on == 0)    
                {
                    std::cout << std::endl << "Finished motion by the user !!!" << std::endl;   
                    return franka::MotionFinished(cmd);   
                }    

                if(index >= N+100)          
                {   
                    // clear = 0;
                    std::cout << std::endl << "Collection Finished" << std::endl;   
                    return franka::MotionFinished(cmd);
                    // return cmd;     
                }
                
                return cmd;
                     
        };   
            robot.control(impedance_control_callback); 
            robot.automaticErrorRecovery();   
        } catch (franka::Exception const& e) {
            std::cout << e.what() << std::endl;   
            return collect_data;
        }

        robot.automaticErrorRecovery();
        return collect_data;
    }

    int move_cartesian(VectorXd position_d) {
    try {
        robot.setCollisionBehavior(
            {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}}, {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
            {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}}, {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
            {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}}, {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}},
            {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}}, {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}});

        std::array<double, 16> initial_pose;
        double time = 0.0;

        double T = 5.0; 

        robot.control([&](const franka::RobotState& robot_state, franka::Duration period) 
                    -> franka::CartesianPose {
        time += period.toSec();

        if (time == 0.0) {
            initial_pose = robot_state.O_T_EE;
        }

        std::array<double, 16> new_pose = initial_pose;

        // Minimum-jerk 插值系数
        double tau = std::min(time / T, 1.0);
        double s = 10 * pow(tau, 3) - 15 * pow(tau, 4) + 6 * pow(tau, 5);

        // 只修改平移部分 (x, y, z)
        new_pose[12] = initial_pose[12] + s * (position_d[0] - initial_pose[12]);
        new_pose[13] = initial_pose[13] + s * (position_d[1] - initial_pose[13]);
        new_pose[14] = initial_pose[14] + s * (position_d[2] - initial_pose[14]);

        if (time >= T) {
            std::cout << "\nFinished motion, shutting down example" << std::endl;
            return franka::MotionFinished(new_pose);
        }
        return new_pose;
        });
    } catch (const franka::Exception& e) {
        std::cout << e.what() << std::endl;
        return -1;
    }
    return 0;
    }

    void stop_zmq_instance() {
        stop_zmq();
    }


    /////////////////////////////////////////////////////
    Eigen::MatrixXd robot_state;  
    Eigen::MatrixXd robot_joint_state;          

    Eigen::Matrix<double, 7, 1> home_joint_state;        
    Eigen::Matrix<double, 7, 1> q_d_nullspace_;         

    // current joint position and joint velocity     
    Eigen::Matrix<double, 7, 1> q;       
    Eigen::Matrix<double, 7, 1> dq;       
    Eigen::Matrix<double, 6, 7> jacobian;      
    Eigen::Matrix<double, 7, 1> ext_tau;   

    // jacobian maxtrix
    std::array<double, 42> jacobian_array;     

    // initial pose   
    std::array<double, 16> current_pose;         

    int N;  
    int real_feedback;  

    // stiffness damping 
    Eigen::Matrix<double, 6, 6> stiffness, damping;       

    ///////////// cartesian space //////////////
    Eigen::Matrix<double, 6, 1> d_ee;         
    Eigen::Matrix<double, 6, 1> ee;     
    Eigen::Matrix<double, 6, 1> ee_f;            

    Eigen::Matrix<double, 6, 1> error;     

    Eigen::Vector3d current_position;       
    Eigen::Quaterniond current_orientation;                      
    Eigen::Affine3d current_transform;  

    double translational_stiffness;          
    double rotational_stiffness;      
    double nullspace_stiffness_;         

private:   

    franka::Robot robot;     
    franka::Model model;   
    franka::RobotState state_t;    

};  


namespace py = pybind11;       

PYBIND11_MODULE(franka_patient, m) {
    m.doc() = R"pbdoc(  
        Pybind11 example plugin   
        -----------------------   

        .. currentmodule:: cmake_example  

        .. autosummary::  
           :toctree: _generate

           add   
           subtract    
    )pbdoc";  

    m.def("sigint_q_step", &sigint_q_step, R"pbdoc(  
        sigint_q_step  
        )pbdoc");

    // ZMQ
    m.def("stop_zmq", &stop_zmq, "Stop ZMQ threads and clean up");

    py::class_<FrankaPatient>(m, "FrankaPatient", py::dynamic_attr())  
        .def(py::init<const double, const double, const double &>())  
        .def("get_current_state", &FrankaPatient::get_current_state)     
        .def("move_to_target", &FrankaPatient::move_to_target)    
        .def("move_collect", &FrankaPatient::move_collect)
        .def("move_cartesian", &FrankaPatient::move_cartesian)
        .def("zero_force", &FrankaPatient::zero_force)
        .def("stop_zmq", &FrankaPatient::stop_zmq_instance);

}  