from torchvision.models.segmentation.deeplabv3 import DeepLabHead
from torchvision import models
import torch


def get_deeplabv3(weight_path, device):
    model = models.segmentation.deeplabv3_resnet50(pretrained=True, progress=True)
    model.classifier = DeepLabHead(2048, 3)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    return model.to(device).eval()
