import torch


@torch.inference_mode()
def predict_tta(model, imgs):

    probs = 0

    for flip in (False, True):

        x = (
            torch.flip(imgs, dims=[3])
            if flip
            else imgs
        )

        for k in range(4):

            rotated = torch.rot90(
                x,
                k=k,
                dims=[2, 3]
            )

            logits = model(rotated)

            probs = probs + logits.float().softmax(dim=1)

    return probs / 8