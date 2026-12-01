import timm

MODEL_NAME = "vit_small_patch16_dinov3.lvd1689m"
NUM_CLASSES = 10

def build_model(pretrained=True):
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=NUM_CLASSES)

def configure_training(model, mode="full"):
    if mode not in ("linear", "partial", "full"):
        raise ValueError(f"Invalid training mode: {mode}")

    # Freeze all parameters
    model.requires_grad_(False)

    if mode == "linear":
        # Train only the classification head
        model.get_classifier().requires_grad_(True)
    elif mode == "partial":
        # Unfreeze the last four transformer blocks
        for block in model.blocks[-4:]:
            block.requires_grad_(True)
        # Unfreeze final normalization
        model.norm.requires_grad_(True)
        # Unfreeze classification head
        model.get_classifier().requires_grad_(True)
    elif mode == "full":
        # Train all model parameters
        model.requires_grad_(True)

    # Count model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable percentage: "f"{100 * trainable_params / total_params:.2f}%")
    return model