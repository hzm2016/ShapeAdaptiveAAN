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

Eigen::VectorXd zmq_data_recv(7); 
std::mutex zmq_mutex;

void zmq_receive_thread() {
    zmq::context_t context(1);
    zmq::socket_t subscriber(context, ZMQ_SUB);
    subscriber.connect("tcp://10.157.174.209:6001");
    subscriber.setsockopt(ZMQ_SUBSCRIBE, "", 0);

    while (true) {
        zmq::message_t msg;
        subscriber.recv(msg);  // 阻塞等待消息
        Eigen::VectorXd recv_vec(7);
        memcpy(recv_vec.data(), msg.data(), 7 * sizeof(double));

        std::lock_guard<std::mutex> lock(zmq_mutex);
        zmq_data_recv = recv_vec;
    }
}


class FrankaPatient{
public:    
    FrankaPatient(
        double input_translation_stiffness,       
        double input_rotation_stiffness,
        double input_null_space_stiffness    
    ) : robot("192.168.3.101"), model(robot.loadModel())  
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
  

        } catch (franka::Exception const& e){
            std::cout << e.what() << std::endl;    
            return std::make_tuple(robot_state, robot_joint_state);    
        }   
        return std::make_tuple(robot_state, robot_joint_state);       
    }   


    MatrixXd move_collect(            
        MatrixXd target_position_list
        // MatrixXd desire_position_list

    )   
    {   
        N = target_position_list.rows();
        Eigen::MatrixXd collect_data(N,6);      
        collect_data.setZero();
        const double translational_stiffness{800.0};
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
        damping(0,0) =20;
        damping(1,1) =20;

        // cout<<"stiffness: "<<stiffness<<endl;
        
        // ZMQ Publish
        zmq::context_t context_pub(1);
        zmq::socket_t pub_socket(context_pub, ZMQ_PUB);
        pub_socket.bind("tcp://0.0.0.0:6001"); 

        // double time_pat = 0;

        // std::thread receiver(zmq_receive_thread);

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

            Eigen::VectorXd zmq_data = Eigen::VectorXd::Zero(5);      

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
            const std::array< double, 3> gravity_earth = { {0., 0., -9.81}};    
            //////////////////////////////////////////////////////////
            // define callback for the torque control loop  
            ////////////////////////////////////////////////////////// 
            std::function<franka::Torques(const franka::RobotState&, franka::Duration)>    
                impedance_control_callback = [&](const franka::RobotState& robot_state,
                                                    franka::Duration period) -> franka::Torques {

                ///////////////////////////////////////////////////////////////// 
                // ZMQ receive
                // Eigen::VectorXd recv_data(7);
                // recv_data.setZero();
                // {
                //     std::lock_guard<std::mutex> lock(zmq_mutex);
                //     recv_data = zmq_data_recv;
                // }
                // // cout<<"zmq_receive:"<<recv_data<<endl;

                // time += period.toSec();    
                // cout << "Time :" << time << endl;   /////////  0.001s  /////////

                // get state variables    
                std::array<double, 7> gravity_array = model.gravity(robot_state);     
                std::array<double, 7> coriolis_array = model.coriolis(robot_state);   
                std::array<double, 42> jacobian_array = model.zeroJacobian(franka::Frame::kEndEffector, robot_state);   

                // convert to Eigen     
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> gravity(gravity_array.data());    
                Eigen::Map<const Eigen::Matrix<double, 7, 1>> coriolis(coriolis_array.data());    
                Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian(jacobian_array.data());    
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
                int clear = 0;
                if(index>N){
                    clear = 1;
                }

                // ZMQ send
                /////////////////////////////////////////////////////////////  
                // Eigen::VectorXd vel = jacobian * dq;
                // // position_d = position;
                  
                zmq_data(0) = position(0);
                zmq_data(1) = position(1);
                // zmq_data(2) = desire_position_list.row(safe_index)(0);
                // zmq_data(3) = desire_position_list.row(safe_index)(1);
                zmq_data(4) = clear;
                // zmq_data(5) = ee_f(1);
                // zmq_data(6) = time;

                // std::string serializedData(reinterpret_cast<const char*>(zmq_data.data()), zmq_data.size()*sizeof(double));
                // zmq::message_t zmqMessage(serializedData.size());
                // memcpy(zmqMessage.data(), serializedData.data(), serializedData.size());
                // pub_socket.send(zmqMessage, zmq::send_flags::none);
          
                ////////////////////////////////////////////////////////////c
                // cout<<"zmq:"<<zmq_data<<endl;
                position_d << target_position_list.row(safe_index)(0),
                            target_position_list.row(safe_index)(1),
                            target_position_list.row(safe_index)(2);
                // cout<<safe_index<<endl;
                

                // Eigen::Matrix<double, 6, 1> error;     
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
        
                tau_task << jacobian.transpose() * (-stiffness * error - damping * (jacobian * dq));
                // Eigen::VectorXd f_back(6);
                // f_back.setZero();
                
                // if (recv_data.isZero()) {  
                //     tau_task = jacobian.transpose() * (-stiffness * error - damping * (jacobian * dq));
                // } 
                // else if (time_pat == recv_data(6)) {
                //     tau_task = jacobian.transpose() * (-stiffness * error - damping * (jacobian * dq));
                // } 
                // else{
                //     double fx = recv_data(4);
                //     double fy = recv_data(5);
                //     f_back << fx, fy, 0, 0, 0, 0;
                //     // cout<<"fx: "<<fx<<endl;
                //     tau_task = -jacobian.transpose() * f_back + jacobian.transpose() * (-stiffness * error - damping * (jacobian * dq));
                // }     

                // time_pat = recv_data(6);

                // tau_task << 0, 0, 0, 0, 0, 0, 0;
                
                // // NULL space 
                // pseudoinverse for nullspace handling    
                // kinematic pseuoinverse   
                Eigen::JacobiSVD<Eigen::MatrixXd> svd(jacobian.transpose(), Eigen::ComputeFullU | Eigen::ComputeFullV); 
                Eigen::JacobiSVD<Eigen::MatrixXd>::SingularValuesType sing_vals_ = svd.singularValues();  
                Eigen::MatrixXd S_ = jacobian.transpose();     
                double lambda_ = 0.2;   
                S_.setZero();   
                for (int i = 0; i < sing_vals_.size(); i++)
                    S_(i, i) = (sing_vals_(i)) / (sing_vals_(i) * sing_vals_(i) + lambda_ * lambda_);

                jacobian_transpose_pinv = svd.matrixV() * S_.transpose() * svd.matrixU().transpose();    
                Null_mat=(Eigen::MatrixXd::Identity(7, 7) -jacobian.transpose() * jacobian_transpose_pinv);  
                null_vect.setZero();   
                null_vect(0)=(q_d_nullspace_(0) - q(0));  
                null_vect(1)=(q_d_nullspace_(1) - q(1));  
                null_vect(2)=(q_d_nullspace_(2) - q(2));   
                null_vect(3)=(q_d_nullspace_(3) - q(3));
                null_vect(4)=(q_d_nullspace_(4) - q(4));
                null_vect(5)=(q_d_nullspace_(5) - q(5));
                null_vect(6)=(q_d_nullspace_(6) - q(6));      

                // nullspace PD control with damping ratio = 1  
                tau_nullspace << (Eigen::MatrixXd::Identity(7, 7) -
                                    jacobian.transpose() * jacobian_transpose_pinv) *
                                    (nullspace_stiffness_ * null_vect - 1*(2.0 * sqrt(nullspace_stiffness_)) * dq);   

                //  Avoid joint limits
                tau_joint_limit.setZero(); 
                if (q(0)>2.85)     { tau_joint_limit(0)=-5; } 
                if (q(0)<-2.85)    { tau_joint_limit(0)=+5; }
                if (q(1)>1.7)      { tau_joint_limit(1)=-5; }
                if (q(1)<-1.7)     { tau_joint_limit(1)=+5; }
                if (q(2)>2.85)     { tau_joint_limit(2)=-5; }
                if (q(2)<-2.85)    { tau_joint_limit(2)=+5; }
                if (q(3)>-0.1)     { tau_joint_limit(3)=-5; }
                if (q(3)<-3.0)     { tau_joint_limit(3)=+5; }
                if (q(4)>2.85)     { tau_joint_limit(4)=-5; }
                if (q(4)<-2.85)    { tau_joint_limit(4)=+5; }
                if (q(5)>3.7)      { tau_joint_limit(5)=-5; }  
                if (q(5)<-0.1)     { tau_joint_limit(5)=+5; }
                if (q(6)>2.8)      { tau_joint_limit(6)=-5; }
                if (q(6)<-2.8)     { tau_joint_limit(6)=+5; }  

                tau_d << tau_task + coriolis + tau_nullspace ; 
                // tau_d << tau_task;
                tau_d << saturateTorqueRate(tau_d, tau_J_d);

                // Output
                if(index<N){
                    collect_data.row(index).head(3) = position;
                    collect_data.row(index).segment(3,3) = ee_f.head(3);
                    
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

                if(index >= N+50)          
                {   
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
        // receiver.join();     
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

    py::class_<FrankaPatient>(m, "FrankaPatient", py::dynamic_attr())  
        .def(py::init<const double, const double, const double &>())  
        .def("get_current_state", &FrankaPatient::get_current_state)     
        .def("move_to_target", &FrankaPatient::move_to_target)    
        .def("move_collect", &FrankaPatient::move_collect); 

}  