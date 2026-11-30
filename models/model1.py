import timm

MODEL_NAME = "convnextv2_base.fcmae_ft_in22k_in1k"
NUM_CLASSES = 10


def build_model(pretrained=True):
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=NUM_CLASSES)