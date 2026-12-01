from models import model1, dinov3

NUM_CLASSES = 10

MODELS = {
    "convnextv2": model1.build_model,
    "dinov3": dinov3.build_model
}

def build_model(model_name, pretrained=True):

    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    return MODELS[model_name](pretrained=pretrained)