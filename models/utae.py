"""U-TAE (Garnot & Landrieu, ICCV 2021) segmentation backbone.

Adapted from utae-paps (https://github.com/VSainteuf/utae-paps,
commit 987874e27a98bb399277f2d55eb010744d26f881, MIT License,
Copyright (c) 2021 VSainteuf). See THIRD_PARTY_NOTICES for full license text.

`stem` selects the layer before the spatial encoder:
    conv   original 2-layer ConvBlock [C, w0, w0] (raw image series)
    light  single 3x3 ConvBlock [C, w0]
    none   no in_conv (input already has w0 channels from TCM window maps)
"""

import torch

import torch.nn as nn

from models.blocks import ConvBlock, DownConvBlock, TemporalAggregator, UpConvBlock
from models.ltae import LTAE2d


class UTAE(nn.Module):
    def __init__(self, input_dim, encoder_widths=(64, 64, 64, 128), decoder_widths=(32, 32, 64, 128),
                 out_conv=(32, 19), str_conv_k=4, str_conv_s=2, str_conv_p=1, agg_mode="att_group",
                 encoder_norm="group", n_head=16, d_model=256, d_k=4, pad_value=0,
                 padding_mode="zeros", stem="conv"):
        super().__init__()
        self.pad_value = pad_value
        encoder_widths, decoder_widths = list(encoder_widths), list(decoder_widths)
        self.n_stages = len(encoder_widths)
        assert encoder_widths[-1] == decoder_widths[-1]
        if stem == "conv":
            self.in_conv = ConvBlock([input_dim, encoder_widths[0], encoder_widths[0]],
                                     pad_value=pad_value, norm=encoder_norm, padding_mode=padding_mode)
        elif stem == "light":
            self.in_conv = ConvBlock([input_dim, encoder_widths[0]], pad_value=pad_value,
                                     norm=encoder_norm, padding_mode=padding_mode)
        else:
            assert input_dim == encoder_widths[0], "stem 'none' needs input_dim == encoder_widths[0]"
            self.in_conv = None
        self.down_blocks = nn.ModuleList(
            DownConvBlock(encoder_widths[i], encoder_widths[i + 1], str_conv_k, str_conv_s, str_conv_p,
                          pad_value=pad_value, norm=encoder_norm, padding_mode=padding_mode)
            for i in range(self.n_stages - 1)
        )
        self.up_blocks = nn.ModuleList(
            UpConvBlock(decoder_widths[i], decoder_widths[i - 1], str_conv_k, str_conv_s, str_conv_p,
                        norm="batch", d_skip=encoder_widths[i - 1], padding_mode=padding_mode)
            for i in range(self.n_stages - 1, 0, -1)
        )
        self.temporal_encoder = LTAE2d(in_channels=encoder_widths[-1], d_model=d_model, n_head=n_head,
                                       mlp=[d_model, encoder_widths[-1]], return_att=True, d_k=d_k)
        self.temporal_aggregator = TemporalAggregator(mode=agg_mode)
        self.out_conv = ConvBlock([decoder_widths[0]] + list(out_conv), padding_mode=padding_mode)

    def forward(self, x, batch_positions, pad_mask=None):
        out = self.in_conv.smart_forward(x) if self.in_conv is not None else x
        feature_maps = [out]
        for block in self.down_blocks:
            feature_maps.append(block.smart_forward(feature_maps[-1]))
        out, att = self.temporal_encoder(feature_maps[-1], batch_positions=batch_positions,
                                         pad_mask=pad_mask)
        for i, block in enumerate(self.up_blocks):
            skip = self.temporal_aggregator(feature_maps[-(i + 2)], pad_mask=pad_mask, attn_mask=att)
            out = block(out, skip)
        return self.out_conv(out)
