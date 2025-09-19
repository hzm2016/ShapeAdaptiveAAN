find_package(Franka REQUIRED)  

# Link to required libraries:
find_package(Threads REQUIRED)   
# find_package(GyemsCan REQUIRED)  
# find_package(spdlog REQUIRED) 
# find_package(Eigen3 REQUIRED NO_MODULE) # Matrix library
find_package(Eigen3 REQUIRED)
find_package(Poco REQUIRED COMPONENTS Foundation)

add_library(examples_common_lib examples_common.cpp)  
target_link_libraries(examples_common_lib PUBLIC 
    Franka::Franka
    Eigen3::Eigen
)   

target_include_directories(examples_common_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}) 
