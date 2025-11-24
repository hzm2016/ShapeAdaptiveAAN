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

Eigen::VectorXd zmq_data_recv(7); 
std::mutex zmq_mutex;
std::atomic<bool> zmq_running(true);

void zmq_receive_thread() {
    zmq::context_t context(1);
    zmq::socket_t subscriber(context, ZMQ_SUB);
    subscriber.setsockopt(ZMQ_RCVHWM, 1);

    subscriber.connect("tcp://10.157.174.209:6002");
    subscriber.setsockopt(ZMQ_SUBSCRIBE, "", 0);

    while (zmq_running) {
        zmq::message_t msg;
        subscriber.recv(msg);
        Eigen::VectorXd recv_vec(7);
        memcpy(recv_vec.data(), msg.data(), 7 * sizeof(double));

        std::lock_guard<std::mutex> lock(zmq_mutex);
        zmq_data_recv = recv_vec;
    }
}

class FrankaTherapist{
public:    
    FrankaTherapist(
        double input_translation_stiffness,       
        double input_rotation_stiffness,
        double input_null_space_stiffness    
    ) : robot("192.168.3.107"), model(robot.loadModel())  
    {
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
        
        robot_joint_state.row(0) = q;    
        robot_joint_state.row(1) = dq;    
        robot_joint_state.row(2) = ext_tau;      

        translational_stiffness = input_translation_stiffness;     
        rotational_stiffness = input_rotation_stiffness;    
        nullspace_stiffness_ = input_null_space_stiffness;     

        stiffness.setZero();    
        stiffness.topLeftCorner(3, 3) << translational_stiffness * Eigen::MatrixXd::Identity(3, 3);    
        stiffness.bottomRightCorner(3, 3) << rotational_stiffness * Eigen::MatrixXd::Identity(3, 3);     

        damping.setZero();   
        damping.topLeftCorner(3, 3) << 1.0/2 * sqrt(translational_stiffness) * Eigen::MatrixXd::Identity(3, 3);    
        damping.bottomRightCorner(3, 3) << 1.0/2 * sqrt(rotational_stiffness) * Eigen::MatrixXd::Identity(3, 3);     

        robot_state.row(0).head(3) = current_position;   
        robot_state.row(1) = current_orientation.coeffs();    
        cout << "current position :" << robot_state.row(0) << endl;  
    }   

    ///////////////////// functions ////////////////////
    std::tuple<MatrixXd, MatrixXd> get_current_state()      
    {      
        try {
            state_t = robot.readOnce();        

            // equilibrium point is the initial position
            Eigen::Affine3d current_transform(Eigen::Matrix4d::Map(state_t.O_T_EE.data()));    
            Eigen::Vector3d current_position(current_transform.translation());     
            Eigen::Quaterniond current_orientation(current_transform.rotation());     

            // jacobian maxtrix    
            jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, state_t);   

            // initial pose            
            current_pose = state_t.O_T_EE_c;         
     

            // current joint position and joint velocity     
            Eigen::Map<const Eigen::Matrix<double, 7, 1>> q(state_t.q.data());       
            Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq(state_t.dq.data());       
            Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian(jacobian_array.data());           
            Eigen::Map<const Eigen::Matrix<double, 7, 1>> ext_tau(state_t.tau_ext_hat_filtered.data());         
            d_ee = jacobian * dq;    

            //////////// ee_force ////////////////

            robot_state.row(0).head(3) = current_position;   
            robot_state.row(1) = current_orientation.coeffs();    

            robot_joint_state.row(0) = q;  
            robot_joint_state.row(1) = dq;    
            robot_joint_state.row(2) = ext_tau;         

        } catch (franka::Exception const& e){
            std::cout << e.what() << std::endl;    
            return std::make_tuple(robot_state, robot_joint_state);      
        }   

        return std::make_tuple(robot_state, robot_joint_state);   
    }   


    std::tuple<MatrixXd, MatrixXd> move_to_home_state(
        Eigen::VectorXd home_joint_state,      
        double speed_factor      
    )   
    {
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
            std::cout << "Motion finished" << std::endl;    

            std::tie(robot_state, robot_joint_state) = get_current_state();  
  

        } catch (franka::Exception const& e){
            std::cout << e.what() << std::endl;    
            return std::make_tuple(robot_state, robot_joint_state);    
        }   
        return std::make_tuple(robot_state, robot_joint_state);       
    }   


    MatrixXd move_follow(
        double translational_stiffness_t,
        double rotational_stiffness_t
    )   
    {   
        // N = desire_position_list.rows(); 
        Eigen::MatrixXd collect_data(160000,9);      
        collect_data.setZero();
        const double translational_stiffness = translational_stiffness_t;
        const double rotational_stiffness = rotational_stiffness_t;
        Eigen::MatrixXd stiffness(6, 6), damping(6, 6);
        stiffness.setZero();
        stiffness.topLeftCorner(3, 3) << translational_stiffness * Eigen::MatrixXd::Identity(3, 3);
        stiffness.bottomRightCorner(3, 3) << rotational_stiffness * Eigen::MatrixXd::Identity(3, 3);
        damping.setZero();
        damping.topLeftCorner(3, 3) << 1.8 * sqrt(translational_stiffness) *
                                        Eigen::MatrixXd::Identity(3, 3);
        damping.bottomRightCorner(3, 3) << 1.8 * sqrt(rotational_stiffness) *
                                            Eigen::MatrixXd::Identity(3, 3);

        
        // ZMQ Publish
        zmq::context_t context_pub(1);
        zmq::socket_t pub_socket(context_pub, ZMQ_PUB);
        pub_socket.setsockopt(ZMQ_SNDHWM, 1);
        pub_socket.bind("tcp://0.0.0.0:6001"); 
        double time_thera = -1;

        zmq_running = true;
        std::thread receiver(zmq_receive_thread);

        Eigen::VectorXd recv_data(7);
        recv_data.setZero();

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
            recv_data = current_position;
            zmq_data_recv(0)=current_position[0];
            zmq_data_recv(1)=current_position[1];

            Eigen::MatrixXd jacobian_transpose_pinv(6, 7);      
            jacobian_transpose_pinv.setZero();      
            Eigen::MatrixXd Null_mat;      
            Eigen::VectorXd null_vect(7);      
            null_vect.setZero();     

            Eigen::Matrix<double, 7, 1> q_d_nullspace_;     
            // set initial state   
            q_d_nullspace_ << 0, -M_PI_4, 0, -3 * M_PI_4, 0, M_PI_2, M_PI_4;    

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
            const std::array< double, 3> gravity_earth = { {0., 0., -9.81}};    
            //////////////////////////////////////////////////////////
            // define callback for the torque control loop  
            ////////////////////////////////////////////////////////// 
            std::function<franka::Torques(const franka::RobotState&, franka::Duration)>    
                impedance_control_callback = [&](const franka::RobotState& robot_state,
                                                    franka::Duration period) -> franka::Torques {

                ///////////////////////////////////////////////////////////////// 
                // ZMQ receive
                {
                    std::lock_guard<std::mutex> lock(zmq_mutex);
                    recv_data = zmq_data_recv;
                }

                time += period.toSec();     
                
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

                // ZMQ send
                /////////////////////////////////////////////////////////////  
                Eigen::VectorXd vel = jacobian * dq;
                Eigen::Vector3d last_position;
                last_position << 0.2, -0.2, 0.55;
                if(recv_data.isZero()){
                    position_d = last_position ;
                    
                }else{
                    position_d <<recv_data(0), recv_data(1), 0.55 ;
                    last_position = position_d;
                }
                
                zmq_data(0) = ee_f(0);
                zmq_data(1) = ee_f(1);
                zmq_data(2) = time;

                std::string serializedData(reinterpret_cast<const char*>(zmq_data.data()), zmq_data.size()*sizeof(double));
                zmq::message_t zmqMessage(serializedData.size());
                memcpy(zmqMessage.data(), serializedData.data(), serializedData.size());
                pub_socket.send(zmqMessage, ZMQ_DONTWAIT);
          
                ////////////////////////////////////////////////////////////c
 
                error.head(3) << position - position_d;  
 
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
        
                tau_task << jacobian.transpose() * (-stiffness * error - damping * (jacobian * dq));    
                
                // // NULL space 
                Eigen::MatrixXd Mass_C = (jacobian * Mass.inverse() * jacobian.transpose()).inverse();
                Eigen::MatrixXd Nullspace = Eigen::MatrixXd::Identity(7, 7) - Mass.inverse() * jacobian.transpose() * Mass_C * jacobian;  

                tau_d << tau_task + 1.0 * Nullspace.transpose() * (q_d_nullspace_ - q);

                if(index<80000){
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
                return cmd;     
        };   
            robot.control(impedance_control_callback);    
            robot.automaticErrorRecovery();   
        } catch (franka::Exception const& e) {
            std::cout << e.what() << std::endl;   
            zmq_running = false;
            receiver.detach();
            return collect_data;     
        }

        robot.automaticErrorRecovery();
        zmq_running = false;
        receiver.detach();    
        return collect_data;   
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

PYBIND11_MODULE(franka_therapist, m) {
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

    py::class_<FrankaTherapist>(m, "FrankaTherapist", py::dynamic_attr())  
        .def(py::init<const double, const double, const double &>())  
        .def("get_current_state", &FrankaTherapist::get_current_state)     
        .def("move_to_target", &FrankaTherapist::move_to_home_state)    
        .def("move_follow", &FrankaTherapist::move_follow); 

}  