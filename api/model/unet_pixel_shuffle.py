from torch import nn
import torch


# Down-Sample
class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        x = self.encoder(x)
        return x


# Up-Sample
class Decoder(nn.Module):
    def __init__(self, in_channels, out_channels) -> None:
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True),
        )

    def forward(self, x1, x2):
        x1 = self.decoder(x1)
        x = x1 + x2
        return x


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.enc_1 = Encoder(n_channels, 64)
        self.enc_2 = Encoder(64, 128)
        self.enc_3 = Encoder(128, 256)
        self.enc_4 = Encoder(256, 512)
        self.enc_5 = Encoder(512, 512)

        self.dec_1 = Decoder(512, 512 * 4)
        self.dec_2 = Decoder(512, 256 * 4)
        self.dec_3 = Decoder(256, 128 * 4)
        self.dec_4 = Decoder(128, 64 * 4)

        self.last_decoder = nn.Sequential(
            nn.Conv2d(64, n_classes * 4, kernel_size=3, padding=1), nn.PixelShuffle(2)
        )

    def forward(self, x):
        x1 = self.enc_1(x)
        x2 = self.enc_2(x1)
        x3 = self.enc_3(x2)
        x4 = self.enc_4(x3)
        x5 = self.enc_5(x4)

        x = self.dec_1(x5, x4)
        x = self.dec_2(x, x3)
        x = self.dec_3(x, x2)
        x = self.dec_4(x, x1)

        x = self.last_decoder(x)

        return x


def get_unet(device, weight_path):
    model = UNet(n_channels=3, n_classes=3)  # Adjust n_classes as needed
    model.load_state_dict(torch.load(weight_path, map_location=device))
    return model.to(device).eval()  # Set to eval mode for inference
