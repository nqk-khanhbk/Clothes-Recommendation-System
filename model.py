import torch.nn as nn

class ResidalLayer(nn.Module):
    def __init__(self, in_channel, out_channel_1, out_channel_2, out_channel_3, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, out_channel_1, 1, bias=False), nn.BatchNorm2d(out_channel_1), nn.ReLU(True),
            nn.Conv2d(out_channel_1, out_channel_2, 3, stride, 1, bias=False), nn.BatchNorm2d(out_channel_2), nn.ReLU(True),
            nn.Conv2d(out_channel_2, out_channel_3, 1, bias=False), nn.BatchNorm2d(out_channel_3)
        )
        self.downsample = None
        if stride != 1 or in_channel != out_channel_3:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channel, out_channel_3, 1, stride, bias=False), nn.BatchNorm2d(out_channel_3)
            )

    def forward(self, x):
        identity = x
        out = self.conv(x)
        if self.downsample is not None: identity = self.downsample(x)
        return nn.ReLU(True)(out + identity)

class ResNet50(nn.Module):
    def __init__(self, num_classes=13):
        super().__init__()
        self.conv0 = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(3, 2, 1)
        )
        self.layers = nn.Sequential(
            ResidalLayer(64, 64, 64, 256), ResidalLayer(256, 64, 64, 256), ResidalLayer(256, 64, 64, 256),
            ResidalLayer(256, 128, 128, 512, 2), ResidalLayer(512, 128, 128, 512), ResidalLayer(512, 128, 128, 512), ResidalLayer(512, 128, 128, 512),
            ResidalLayer(512, 256, 256, 1024, 2), ResidalLayer(1024, 256, 256, 1024), ResidalLayer(1024, 256, 256, 1024), ResidalLayer(1024, 256, 256, 1024), ResidalLayer(1024, 256, 256, 1024), ResidalLayer(1024, 256, 256, 1024),
            ResidalLayer(1024, 512, 512, 2048, 2), ResidalLayer(2048, 512, 512, 2048), ResidalLayer(2048, 512, 512, 2048)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.conv0(x)
        x = self.layers(x)
        x = self.avg_pool(x)
        features = self.flatten(x)
        logits = self.fc(features)
        return logits, features