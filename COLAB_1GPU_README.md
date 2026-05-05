# Colab Pro+ 1-GPU Run

This branch is for Google Colab Pro+ execution with one visible GPU.

Setup in Colab:
from google.colab import drive
drive.mount('/content/drive')

Clone and open branch:
%cd /content/drive/MyDrive
!git clone https://github.com/hhazals/pso-cuda-project.git
%cd /content/drive/MyDrive/pso-cuda-project
!git checkout colab-1gpu

If repo already exists:
%cd /content/drive/MyDrive/pso-cuda-project
!git checkout colab-1gpu
!git pull origin colab-1gpu

Required data:
Put data.csv inside /content/drive/MyDrive/pso-cuda-project/data.csv

Install dependencies:
!pip install -q scikit-learn xgboost matplotlib seaborn pandas numpy scipy

Run diagnostic:
!python cuda_diagnostic.py

Start PSO:
!chmod +x run_colab_1gpu.sh
!./run_colab_1gpu.sh

Monitor:
!tail -f 

Resume:
If Colab disconnects, mount Drive again, return to the repo folder, and rerun:
!./run_colab_1gpu.sh

Do not use FORCE_FRESH_PSO=1 unless you intentionally want to restart from zero.
