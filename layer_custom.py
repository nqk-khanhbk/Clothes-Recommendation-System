import torch.nn as nn

class CustomConv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        # Gọi hàm khởi tạo chuẩn của PyTorch
        super().__init__(
            in_channels=in_channels, 
            out_channels=out_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            bias=bias
        )

class CustomLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features=in_features, out_features=out_features, bias=bias)

class CustomBatchNorm2d(nn.BatchNorm2d):
    def __init__(self, num_features):
        super().__init__(num_features=num_features)

class CustomReLU(nn.ReLU):
    def __init__(self, inplace=False):
        super().__init__(inplace=inplace)