import re
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 10
DINO = "vit_base_patch14_dinov2.lvd142m"
CNX = "convnext_base.fb_in22k_ft_in1k"
IMG = 252                                   # same size as your current pipeline


class DualNet(nn.Module):
    def __init__(self, pretrained=True, drop_path=0.1, branch_drop=0.15):
        super().__init__()
        self.a = timm.create_model(DINO, pretrained=pretrained, num_classes=0,
                                   img_size=IMG, drop_path_rate=drop_path)
        self.b = timm.create_model(CNX, pretrained=pretrained, num_classes=0,
                                   drop_path_rate=drop_path)
        self.na = nn.LayerNorm(self.a.num_features)      # puts both feature sets on a similar scale
        self.nb = nn.LayerNorm(self.b.num_features)
        self.head = nn.Linear(self.a.num_features + self.b.num_features, NUM_CLASSES)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.branch_drop = branch_drop

    def forward(self, x):
        xa = x if x.shape[-1] == IMG else F.interpolate(x, size=(IMG, IMG), mode="bilinear",
                                                        align_corners=False)
        fa = self.na(self.a(xa))
        fb = self.nb(self.b(x))
        if self.training and self.branch_drop > 0:       # randomly silence one branch per image
            r = torch.rand(x.size(0), 1, device=x.device)
            fa = fa * (r >= self.branch_drop).to(fa.dtype)
            fb = fb * (r <= 1 - self.branch_drop).to(fb.dtype)
        return self.head(torch.cat([fa, fb], dim=1))


def build_model(pretrained=True):
    return DualNet(pretrained=pretrained)


def param_groups(model, head_lr, backbone_lr, decay=0.8, wd=0.05, cnn_mult=2.0, cnn_decay=0.9):
    """DINOv2: layer-wise decay by block. ConvNeXt: decay by stage, higher base lr. Head: head_lr."""
    n_vit = len(model.a.blocks)
    buckets = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("a."):
            sub = name[2:]
            m = re.match(r"blocks\.(\d+)\.", sub)
            if m:
                depth = int(m.group(1)) + 1
            elif sub.startswith(("patch_embed", "cls_token", "pos_embed", "reg_token")):
                depth = 0
            else:
                depth = n_vit                             # final norm
            lr = backbone_lr * decay ** (n_vit - depth)
        elif name.startswith("b."):
            sub = name[2:]
            m = re.match(r"stages\.(\d+)\.", sub)
            if m:
                depth = int(m.group(1)) + 1
            elif sub.startswith("stem"):
                depth = 0
            else:
                depth = 4                                 # head norm
            lr = backbone_lr * cnn_mult * cnn_decay ** (4 - depth)
        else:
            lr = head_lr                                  # head, na, nb
        no_wd = p.ndim <= 1 or any(k in name for k in ("cls_token", "pos_embed", "reg_token"))
        buckets.setdefault((lr, 0.0 if no_wd else wd), []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": w} for (lr, w), ps in buckets.items()]