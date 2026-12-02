# First step
''' !ls /kaggle/input/datasets/nicolaschrisbrand/an2dl-data'''

# Second Step
''' !git clone -b nico/alien-filter https://github.com/niconeulab/an2dl-challenge.git /kaggle/working/an2dl-challenge
%cd /kaggle/working/an2dl-challenge'''

# Third Step
'''# import yaml
from scripts.train import train
from scripts.predict import predict

with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)

cfg["data"]["root"] = "/kaggle/input/datasets/nicolaschrisbrand/an2dl-data"
cfg["data"]["splits_dir"] = "/kaggle/working/an2dl-challenge/data/splits"
cfg["output_dir"] = "/kaggle/working/outputs"
cfg["train"]["debug"] = False   # first a quick test, then set to False
cfg["train"]["batch_size"] = 32

train(cfg)
predict(cfg)'''