import yaml
from scripts.train import train
from scripts.predict import predict


def main():
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    train(cfg)     # train + evaluate every epoch, report for the best epoch
    predict(cfg)   # writes outputs/submissions/submission.csv


if __name__ == "__main__":
    main()