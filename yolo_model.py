# import torch
# import torch.nn as nn

# class ConvBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, k=3, s=1, p=1):
#         super().__init__()
#         self.conv = nn.Conv2d(in_channels, out_channels, k, s, p, bias=False)
#         self.bn = nn.BatchNorm2d(out_channels)
#         self.act = nn.SiLU()

#     def forward(self, x):
#         return self.act(self.bn(self.conv(x)))

# class CSPBlock(nn.Module):
#     def __init__(self, in_channels, out_channels):
#         super().__init__()
#         hidden = out_channels // 2
#         self.layer1 = ConvBlock(in_channels, hidden)
#         self.layer2 = ConvBlock(hidden, out_channels)

#     def forward(self, x):
#         return self.layer2(self.layer1(x)) + x

# class YOLOv12(nn.Module):
#     def __init__(self, num_classes=80):
#         super().__init__()
#         # Backbone
#         self.layer1 = ConvBlock(3, 32, 3, 1)
#         self.layer2 = ConvBlock(32, 64, 3, 2)
#         self.layer3 = CSPBlock(64, 64)
#         self.layer4 = ConvBlock(64, 128, 3, 2)
#         self.layer5 = CSPBlock(128, 128)
#         self.layer6 = ConvBlock(128, 256, 3, 2)
#         self.layer7 = CSPBlock(256, 256)
#         # Detection Head
#         self.head = nn.Sequential(
#             nn.Conv2d(256, 128, 1),
#             nn.SiLU(),
#             nn.Conv2d(128, (num_classes + 5) * 3, 1)
#         )

#     def forward(self, x):
#         x = self.layer1(x)
#         x = self.layer2(x)
#         x = self.layer3(x)
#         x = self.layer4(x)
#         x = self.layer5(x)
#         x = self.layer6(x)
#         x = self.layer7(x)
#         return self.head(x)




import torch
import torch.nn as nn

#-----------------------------
# Basic convolution block
#-----------------------------
class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        p = k // 2 if p is None else p
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

#-----------------------------
# Bottleneck block (with shortcut)
#-----------------------------
class Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5):
        super().__init__()
        hidden = int(c2 * e)
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(hidden, c2, 3, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

#-----------------------------
# CSP block (Cross Stage Partial)
#-----------------------------
class C3(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=True, e=0.5):
        super().__init__()
        hidden = int(c2 * e)
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(c1, hidden, 1, 1)
        self.cv3 = Conv(2 * hidden, c2, 1, 1)
        self.m = nn.Sequential(*[Bottleneck(hidden, hidden, shortcut, e=1.0) for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))

#-----------------------------
# SPPF (Spatial Pyramid Pooling - Fast)
#-----------------------------
class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__()
        hidden = c1 // 2
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.cv2 = Conv(hidden * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))

#-----------------------------
# YOLOv5 Model
#-----------------------------
class YOLOv5(nn.Module):
    def __init__(self, num_classes=80, anchors=((10,13, 16,30, 33,23),
                                               (30,61, 62,45, 59,119),
                                               (116,90, 156,198, 373,326))):
        super().__init__()
        self.num_classes = num_classes
        self.anchors = anchors
        self.num_outputs = num_classes + 5  # [x, y, w, h, obj] + classes

        # Backbone (CSPDarknet)
        self.layer1 = Conv(3, 32, 3, 1)
        self.layer2 = Conv(32, 64, 3, 2)
        self.layer3 = C3(64, 64, n=1)
        self.layer4 = Conv(64, 128, 3, 2)
        self.layer5 = C3(128, 128, n=3)
        self.layer6 = Conv(128, 256, 3, 2)
        self.layer7 = C3(256, 256, n=3)
        self.layer8 = Conv(256, 512, 3, 2)
        self.layer9 = C3(512, 512, n=1)
        self.sppf = SPPF(512, 512)

        # Neck (FPN + PANet)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.reduce_conv1 = Conv(512, 256, 1, 1)
        self.c3_1 = C3(512, 256, n=1, shortcut=False)

        self.reduce_conv2 = Conv(256, 128, 1, 1)
        self.c3_2 = C3(256, 128, n=1, shortcut=False)

        self.down_conv1 = Conv(128, 256, 3, 2)
        self.c3_3 = C3(512, 256, n=1, shortcut=False)

        self.down_conv2 = Conv(256, 512, 3, 2)
        self.c3_4 = C3(1024, 512, n=1, shortcut=False)

        # Detection heads (3 scales)
        self.detect_small = nn.Conv2d(128, len(anchors[0]) * self.num_outputs, 1)
        self.detect_medium = nn.Conv2d(256, len(anchors[1]) * self.num_outputs, 1)
        self.detect_large = nn.Conv2d(512, len(anchors[2]) * self.num_outputs, 1)

    def forward(self, x):
        # Backbone
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x5 = self.layer5(x4)
        x6 = self.layer6(x5)
        x7 = self.layer7(x6)
        x8 = self.layer8(x7)
        x9 = self.layer9(x8)
        x_sppf = self.sppf(x9)

        # Neck
        y1 = self.upsample(self.reduce_conv1(x_sppf))
        y1 = torch.cat([y1, x7], dim=1)
        y1 = self.c3_1(y1)

        y2 = self.upsample(self.reduce_conv2(y1))
        y2 = torch.cat([y2, x5], dim=1)
        y2 = self.c3_2(y2)

        y3 = self.down_conv1(y2)
        y3 = torch.cat([y3, y1], dim=1)
        y3 = self.c3_3(y3)

        y4 = self.down_conv2(y3)
        y4 = torch.cat([y4, x_sppf], dim=1)
        y4 = self.c3_4(y4)

        # Detection heads (3 outputs)
        out_small = self.detect_small(y2)   # small objects
        out_medium = self.detect_medium(y3) # medium objects
        out_large = self.detect_large(y4)   # large objects

        return [out_small, out_medium, out_large]

#-----------------------------
# Test model
#-----------------------------
if __name__ == "__main__":
    model = YOLOv5(num_classes=80)
    x = torch.randn(1, 3, 640, 640)
    outs = model(x)
    for o in outs:
        print(o.shape)
