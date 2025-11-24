# 🦾Shaped Adeptive ANN
---
## 🎬 Project Introduction
This project contains two modules — **therapist** and **patient** — used for a therapist-in-the-loop robot rehabilitation framework based on the Franka Emika robot and ZeroMQ communication.

👉 **[🎥 Watch the introduction and experiment video here](https://youtu.be/NJa00j2oEMo)** 

## 🧩 Build Instructions

### 1. Prerequisites

Before building, make sure the following packages and libraries are installed:

| Package | Description | Installation (Ubuntu Example) |
|----------|--------------|-------------------------------|
| **CMake ≥ 3.4** | Build system generator | `sudo apt install cmake` |
| **libfranka** | Franka Emika robot library | [Franka official installation guide](https://frankarobotics.github.io/docs/) |
| **Eigen3** | Linear algebra library | `sudo apt install libeigen3-dev` |
| **Poco (Foundation)** | Utility and communication library | `sudo apt install libpoco-dev` |
| **ZeroMQ (libzmq)** | Communication middleware | `sudo apt install libzmq3-dev` |
| **PkgConfig** | Used to locate libraries | `sudo apt install pkg-config` |
| **pybind11** | Python–C++ binding tool | `pip install pybind11` |

> ⚠️ **Note:**  
> If you use a virtual environment, make sure the `pybind11` CMake path is set correctly in `CMakeLists.txt`:
> ```cmake
> set(pybind11_DIR "/home/USERNAME/miniconda3/envs/tele/lib/python3.9/site-packages/pybind11/share/cmake/pybind11")
> ```
> Replace `USERNAME` with your actual username.

---

### 2. Directory Structure
/therapist
/patient

Each folder has its own `CMakeLists.txt` file and must be built **independently**.

---

### 3. Build Steps

#### 🧠 Build the Therapist/Patient Module
```bash
cd therapist(/cd patient)
cmake .
make -j4



## 🚀 Run Example

### 1. Start the Therapist Control Node
This script connects to the **Franka robot** and executes therapist-side control commands.

```bash
cd therapist
python therapist_control.py

### 2. Start the Therapist Display Node
This module visualizes real-time motion trajectories and interaction data.

```bash
cd therapist
python therapist_display.py

### 3. Start the Patient Control Node

This script simulates or controls the patient-side device
and reproduces a predefined trajectory (triangle or rectangle).

```bash
cd patient
python patient_control.py --shape triangle

### 4. Termination

Press Ctrl + C in each terminal to safely stop execution.

The therapist control node will send a stop command to the robot.
The patient control node will terminate its trajectory loop.
The display window will close automatically.