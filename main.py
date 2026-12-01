import argparse
import yaml

from scripts.train import train
from scripts.predict import predict

def main():
    parser = argparse.ArgumentParser(description="Galaxy classification pipeline")

    parser.add_argument("--config", type=str, required=True, help="Path to the YAML configuration file")

    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg)
    predict(cfg)

if __name__ == "__main__":
    main()