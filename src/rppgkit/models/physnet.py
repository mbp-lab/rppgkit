# SPDX-License-Identifier: GPL-3.0-only AND MIT
"""The PhysNet network: a 3D CNN from face video chunks to the pulse signal.

Yu et al., "Remote Photoplethysmograph Signal Measurement from Facial Videos Using
Spatio-Temporal Networks", BMVC 2019.

`PhysNetModel` is the original author's network (github.com/ZitongYu/PhysNet, MIT
licence; see THIRD_PARTY_NOTICES.md), with changes marked "rppgkit:". Input, target,
loss and optimizer are chosen by the method, `rppgkit.methods.physnet.PhysNet`.
"""

import torch
from torch import nn


class PhysNetModel(nn.Module):
    """The original PhysNet_padding_Encoder_Decoder_MAX: (B, 3, T, H, W) -> (B, T).

    Args:
        frames: Chunk length T the model is built for; the final pooling outputs
            this many samples.
    """

    def __init__(self, frames: int) -> None:
        super().__init__()

        # Layer names (ConvBlock1, MaxpoolSpa, poolspa, ...) are the original code's,
        # not snake_case: they are the state_dict keys, so its checkpoints load as is.
        self.ConvBlock1 = nn.Sequential(
            nn.Conv3d(3, 16, [1, 5, 5], stride=1, padding=[0, 2, 2]),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )
        self.ConvBlock2 = nn.Sequential(
            nn.Conv3d(16, 32, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        self.ConvBlock3 = nn.Sequential(
            nn.Conv3d(32, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.ConvBlock4 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.ConvBlock5 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.ConvBlock6 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.ConvBlock7 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.ConvBlock8 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.ConvBlock9 = nn.Sequential(
            nn.Conv3d(64, 64, [3, 3, 3], stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )

        self.upsample = nn.Sequential(
            nn.ConvTranspose3d(
                in_channels=64,
                out_channels=64,
                kernel_size=[4, 1, 1],
                stride=[2, 1, 1],
                padding=[1, 0, 0],
            ),
            nn.BatchNorm3d(64),
            nn.ELU(),
        )
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose3d(
                in_channels=64,
                out_channels=64,
                kernel_size=[4, 1, 1],
                stride=[2, 1, 1],
                padding=[1, 0, 0],
            ),
            nn.BatchNorm3d(64),
            nn.ELU(),
        )

        self.ConvBlock10 = nn.Conv3d(64, 1, [1, 1, 1], stride=1, padding=0)

        self.MaxpoolSpa = nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2))
        self.MaxpoolSpaTem = nn.MaxPool3d((2, 2, 2), stride=2)

        self.poolspa = nn.AdaptiveAvgPool3d((frames, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predicts the rPPG signal of a batch of chunks.

        Args:
            x: Face video chunks, shape (B, 3, T, H, W); T must be divisible by 4.

        Returns:
            The rPPG signal, shape (B, T).
        """
        # rppgkit: returns only the rPPG; the original also returns 3 feature maps.
        length = x.shape[2]

        x = self.ConvBlock1(x)  # [16, T, H, W]
        x = self.MaxpoolSpa(x)  # [16, T, H/2, W/2]
        x = self.ConvBlock2(x)  # [32, T, H/2, W/2]
        x = self.ConvBlock3(x)  # [64, T, H/2, W/2]
        x = self.MaxpoolSpaTem(x)  # [64, T/2, H/4, W/4], temporal halve
        x = self.ConvBlock4(x)
        x = self.ConvBlock5(x)
        x = self.MaxpoolSpaTem(x)  # [64, T/4, H/8, W/8]
        x = self.ConvBlock6(x)
        x = self.ConvBlock7(x)
        x = self.MaxpoolSpa(x)  # [64, T/4, H/16, W/16]
        x = self.ConvBlock8(x)
        x = self.ConvBlock9(x)
        x = self.upsample(x)  # [64, T/2, ...]
        x = self.upsample2(x)  # [64, T, ...]
        x = self.poolspa(x)  # [64, T, 1, 1]
        x = self.ConvBlock10(x)  # [1, T, 1, 1]
        return x.view(-1, length)
