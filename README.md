# ICRA2026TELE

# make code 
cmake -DFranka_DIR=~/libfranka/build -DCMAKE_BUILD_TYPE=Release

make  

---

## ⚙️ Installation
Clone the repo:
```bash
git clone https://github.com/your-username/ShapeAdaptiveAAN.git
cd ShapeAdaptiveAAN


# run franka control code   
python franka_writing_ctl.py    

python franka_tele_rehab_plot.py --vis_flag 2  


# visualize franka robot writing state   
python franka_plot.py --index 0 --font_name 'yi' --chin_font_name '一' --word_path '/data/word_images/Desired_path' --vis_flag 3 --des_vel 0.03  


# generate desired robot path 
python franka_plot.py --index 0 --font_name 'yi' --chin_font_name '一' --word_path '/data/word_images/Desired_path' --vis_flag 5  