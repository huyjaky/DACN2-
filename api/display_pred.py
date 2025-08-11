import torch
from torchvision import transforms
from PIL import Image
import numpy as np

img_size = (256, 256)
transform = transforms.Compose(
    [
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)


@torch.inference_mode()
def model_pred_unet(model, image_path: str, device: str):
    model.eval()
    raw_image = Image.open(image_path).convert("RGB")
    image = transform(raw_image).unsqueeze(0).to(device)
    output = model(image)  # [1, num_classes, H, W]

    mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()  # [H, W]

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    color_mask[mask == 0] = [68, 1, 84]  # tím (#440154)
    color_mask[mask == 1] = [253, 231, 37]  # vàng (#fde725)

    return Image.fromarray(color_mask)


@torch.inference_mode()
def model_pred_deeplabv3(model, image_path: str, device: str):
    model.eval()
    raw_image = Image.open(image_path).convert("RGB")
    image = transform(raw_image).unsqueeze(0).to(device)
    output = model(image)  # [1, num_classes, H, W]

    mask = torch.argmax(output["out"], dim=1).squeeze(0).cpu().numpy()  # [H, W]

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    color_mask[mask == 0] = [68, 1, 84]  # tím (#440154)
    color_mask[mask == 1] = [253, 231, 37]  # vàng (#fde725)

    return Image.fromarray(color_mask)



@torch.inference_mode()
def model_pred_lraspp(model, image_path: str, device: str):
    model.eval()
    raw_image = Image.open(image_path).convert("RGB")
    image = transform(raw_image).unsqueeze(0).to(device)
    output = model(image)  # [1, num_classes, H, W]

    mask = torch.argmax(output["out"], dim=1).squeeze(0).cpu().numpy()  # [H, W]

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    color_mask[mask == 0] = [68, 1, 84]  # tím (#440154)
    color_mask[mask == 1] = [253, 231, 37]  # vàng (#fde725)

    return Image.fromarray(color_mask)
