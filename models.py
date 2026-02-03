import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, conv_num=2):
        super().__init__()
        layers = []
        for i in range(conv_num):
            layers.append(nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, padding=1))
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, conv_num=2):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = ConvBlock(in_ch + skip_ch, out_ch, conv_num)

    def forward(self, x, skip):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, base_ch=64, conv_block_num=4, conv_num=2):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_channels
        self.skips = []
        for i in range(conv_block_num):
            out_ch = base_ch * 2 ** i
            self.encoders.append(ConvBlock(ch, out_ch, conv_num))
            self.pools.append(nn.MaxPool2d(2))
            ch = out_ch

        self.bottleneck = ConvBlock(ch, ch * 2, conv_num)

        # 两个 decoder 分支（降噪，反卷积）
        self.decoder1 = self._make_decoder(ch * 2, ch, conv_block_num, conv_num)
        self.decoder2 = self._make_decoder(ch * 2, ch, conv_block_num, conv_num)

        self.final1 = nn.Conv2d(base_ch, 1, 1)  # 降噪输出
        self.final2 = nn.Conv2d(base_ch, 1, 1)  # 反卷积输出

    def _make_decoder(self, in_ch, skip_ch_start, depth, conv_num):
        decoders = nn.ModuleList()
        ch = in_ch
        for i in range(depth):
            skip_ch = skip_ch_start // 2 ** i
            out_ch = skip_ch
            decoders.append(UpBlock(ch, skip_ch, out_ch, conv_num))
            ch = out_ch
        return decoders

    def forward(self, x):
        skips = []
        out = x
        for enc, pool in zip(self.encoders, self.pools):
            out = enc(out)
            skips.append(out)
            out = pool(out)

        out = self.bottleneck(out)

        # 分支1：降噪
        out1 = out
        for dec, skip in zip(self.decoder1, reversed(skips)):
            out1 = dec(out1, skip)
        out1 = self.final1(out1)

        # 分支2：反卷积
        out2 = out
        for dec, skip in zip(self.decoder2, reversed(skips)):
            out2 = dec(out2, skip)
        out2 = self.final2(out2)

        return out1, out2
