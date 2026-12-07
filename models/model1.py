import timm
import torch.nn as nn

MODEL_NAME = "vit_large_patch14_dinov2.lvd142m"
NUM_CLASSES = 10


def build_model(pretrained=True):
    model = timm.create_model(
        MODEL_NAME, pretrained=pretrained, num_classes=NUM_CLASSES,
        img_size=252,           
        drop_path_rate=0.1,
    )
    nn.init.zeros_(model.head.weight)   # start from uniform predictions (loss = ln 10)
    nn.init.zeros_(model.head.bias)
    return model


def param_groups(model, head_lr, backbone_lr, decay=0.8, wd=0.05):
    n = len(model.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("head"):
            lr, tag = head_lr, "head"
        else:
            if name.startswith("blocks."):
                depth = int(name.split(".")[1]) + 1
            elif name.startswith(("norm", "fc_norm")):
                depth = n
            else:
                depth = 0                       # cls_token, pos_embed, patch_embed
            lr, tag = backbone_lr * decay ** (n - depth), depth
        no_wd = p.ndim <= 1 or name.endswith(("cls_token", "pos_embed", "reg_token"))
        key = (tag, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr, "weight_decay": 0.0 if no_wd else wd}
        groups[key]["params"].append(p)
    return list(groups.values())