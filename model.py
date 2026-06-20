

import torch
import torch.nn as nn


class BasicBlock(nn.Module):


    def __init__(self, in_channle, out_channle, stride = 1, downsample = False):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels = in_channle, out_channels = out_channle, kernel_size = 3, stride = stride, padding = 1, bias = False)

        self.bn1 = nn.BatchNorm2d(num_features = out_channle)


        self.conv2 = nn.Conv2d(in_channels = out_channle, out_channels = out_channle, kernel_size = 3, stride = 1, padding = 1, bias = False)

        self.bn2 = nn.BatchNorm2d(num_features = out_channle)

        self.downsample = downsample

        self.identity_conv = nn.Conv2d(in_channels = in_channle, out_channels = out_channle, kernel_size = 1, stride = stride, padding = 0, bias = False)

        self.identity_bn = nn.BatchNorm2d(num_features = out_channle)

        self.relu = nn.ReLU()


    def forward(self, x):
        identity = x

        if self.downsample:
            identity = self.identity_conv(identity)
            identity = self.identity_bn(identity)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)

        return out

class ResNet34(nn.Module):

    # 传入的shape得是3 * 224 * 224的
    def __init__(self, block, block_num, num_classes):
        super().__init__()
        self.in_channel = 64

        # 3 * 224 * 224
        self.conv1 = nn.Conv2d(in_channels = 3, out_channels = self.in_channel, kernel_size = 7, stride = 2, padding = 3)
        self.bn1 = nn.BatchNorm2d(num_features = self.in_channel)

        # 64 * 112 * 112
        self.maxpool = nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)

        # 64 * 56 * 56
        self.layout1 = self.make_layer(block = block, in_channel = self.in_channel, out_channel = 128, block_num = block_num[0], downsample = True)

        # 128 * 28 * 28
        self.layout2 = self.make_layer(block = block, in_channel = 128, out_channel = 256, block_num = block_num[1], downsample = True)

        # 256 * 14 * 14
        self.layout3 = self.make_layer(block = block, in_channel = 256, out_channel = 512, block_num = block_num[2], downsample = True)

        # 512 * 7 * 7
        self.layout4 = self.make_layer(block = block, in_channel = 512, out_channel = 1024, block_num = block_num[3], downsample = True)

        # 1024 * 4 * 4
        self.avgpool = nn.AvgPool2d(kernel_size = 5, stride = 2, padding = 1)

        # 1024 * 1 * 1
        self.fc = nn.Linear(in_features = 1024, out_features = num_classes)


        self.relu = nn.ReLU()


    def forward(self, x):
        
        # 7 * 7卷积
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layout1(x)
        x = self.layout2(x)
        x = self.layout3(x)
        x = self.layout4(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

        




    def make_layer(self, block, in_channel, out_channel, block_num, downsample = False):
        block_list = []
        if downsample :
            block_list.append(block(in_channel, out_channel, stride = 2, downsample = downsample))
        else:
            block_list.append(block(in_channel, out_channel, stride = 1, downsample = downsample))

        for _ in range(1, block_num):

            block_list.append(block(out_channel, out_channel, stride = 1, downsample = False))


        return nn.Sequential(*block_list)

        

