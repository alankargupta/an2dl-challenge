import timm

MODEL_NAME = "tf_efficientnetv2_s.in21k_ft_in1k"
NUM_CLASSES = 10


def build_model(pretrained=True):
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=NUM_CLASSES)