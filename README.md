# GatorLM
Code for pretraining a language model from scratch, part of the GatorLLM club.
## Instructions for submitting HiPerGator Job:
After cloning the repo to our team6 folder, you need to fill in the HF token in dataset_downloader.py.
Then, each of the .sbatch files has a "GROUP" placeholder that needs to be replaced with the group name.
Run:
```
cd <Folder of repo>
mkdir -p logs
module load conda
conda create -p ./env python=3.12
conda activate ./env
pip install -r requirements.txt
```
Then run the download, this may take many hours or a day. It updates us via discord. It's only a CPU job:
```
cd <Folder of repo>
sbatch dataset_download.sbatch
```
When we get the notification that the download is done, to start the training:
```
cd <Folder of repo>
sbatch pretrain.sbatch
```
