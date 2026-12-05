import timm

MODEL_NAME = "vit_base_patch14_dinov2.lvd142m"
NUM_CLASSES = 10


def build_model(pretrained=True):
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=NUM_CLASSES,  dynamic_img_size=True)