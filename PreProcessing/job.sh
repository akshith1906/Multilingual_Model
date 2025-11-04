#!/bin/bash
#SBATCH -A kcis
#SBATCH -p lovelace 
#SBATCH -n 14
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --mail-type=END

cd ~/SLM
source ~/.bashrc 
conda activate slm

python train.py
