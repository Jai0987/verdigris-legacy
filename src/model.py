import torch
import segmentation_models_pytorch as smp

NUM_CLASSES = 3  # background, bone, soft_tissue


def get_model(weights: str = None) -> smp.Unet:
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if weights is None else None,
        in_channels=3,
        classes=NUM_CLASSES,
        activation=None,
    )
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model
