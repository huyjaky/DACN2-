from torchvision import models
import torch


def get_lraspp(weight_path, device):
    model = models.segmentation.lraspp_mobilenet_v3_large(
        pretrained=True, progress=True
    )
    model.load_state_dict(torch.load(weight_path, map_location=device))
    return model.to(device).eval()
