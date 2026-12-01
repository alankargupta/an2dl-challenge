import torch

from models.dinov3 import build_model


def test_forward():

    model = build_model(pretrained=True)
    model.eval()

    x = torch.randn(8, 3, 256, 256)

    with torch.inference_mode():
        y = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", y.shape)

    assert y.shape == (8, 10)
    assert torch.isfinite(y).all()

    print("DINOv3 test passed!")


if __name__ == "__main__":
    test_forward()