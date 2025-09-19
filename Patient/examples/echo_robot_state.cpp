// Copyright (c) 2017 Franka Emika GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#include <iostream>
#include <sstream>> 
#include <strstream>
// using namespace std; 
#include <franka/exception.h>
#include <franka/robot.h>
#include <Eigen/Dense>

/**
 * @example echo_robot_state.cpp
 * An example showing how to continuously read the robot state.
 */

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <robot-hostname>" << std::endl;
    return -1;
  }

  try {
    franka::Robot robot(argv[1]);  

    size_t count = 0;
    robot.read([&count](const franka::RobotState& robot_state) {
      // Printing to std::cout adds a delay. This is acceptable for a read loop such as this, but
      // should not be done in a control loop.
      // std::array<double, 16> initial_pose; 
      // initial_pose = robot_state.O_T_EE_c;   

      // for(int i =0; i < 16; i++)
      // {
      //   std::cout << initial_pose[i] << std::endl; 
      // }
      // std::cout << "robot state" << initial_pose << std::endl; 
      Eigen::Map<const Eigen::Matrix<double, 7, 1>> q(robot_state.q.data());
      Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq(robot_state.dq.data());
      Eigen::Affine3d transform(Eigen::Matrix4d::Map(robot_state.O_T_EE.data()));
      Eigen::Vector3d position(transform.translation());
      Eigen::Quaterniond orientation(transform.rotation()); 

      std::cout << "Current EE Position :\n" << position << std::endl;   
      std::cout << "Current Joint Position: \n" << q << std::endl;   

      return count++ < 100; 
    });

    std::cout << "Done." << std::endl;
  } catch (franka::Exception const& e) {
    std::cout << e.what() << std::endl;
    return -1;
  }

  return 0;
}
