"""Cross-backbone segmentation wrappers (U-ConvLSTM, 3D U-Net, TSViT).

Supports raw Sentinel-2 sequences or compressed TCM (+ optional SPS) window maps
under the unified training protocol. 3D U-Net (raw) uses no training-time frame
dropout; TSViT uses patch size 2 with FP16 mixed-precision training.
"""

import torch
import torch.nn as nn



class BackboneSegmentor(nn.Module):
    def __init__(self, cfg, info, criterion):
        super().__init__()
        self.cfg = cfg
        n_classes, c = info["num_classes"], info["in_channels"]
        size = int(info.get("image_size", 128))
        self.frontend, self.set_stats = None, None
        if cfg.frontend == "tcm":
            from models.frontends import build_frontend
            from models.segmentor import build_sps
            self.frontend = build_frontend(cfg, c)
            self.set_stats = build_sps(cfg) if cfg.sps else None
            c = cfg.dim
        if cfg.backbone == "uconvlstm":
            from models.official_backbones import RecUNet
            self.net = RecUNet(input_dim=c, encoder_widths=[64, 64, 64, 128], decoder_widths=[32, 32, 64, 128],
                               out_conv=[32, n_classes], str_conv_k=4, str_conv_s=2, str_conv_p=1, temporal="lstm",
                               input_size=size, encoder_norm="group", hidden_dim=64, encoder=False,
                               padding_mode="zeros", pad_value=0, stem="none" if self.frontend is not None else "conv")
        elif cfg.backbone == "unet3d":
            from models.official_backbones import UNet3D
            self.net = UNet3D(c, n_classes, feats=8, pad_value=0, zero_pad=True)
        elif cfg.backbone == "tsvit" and self.frontend is not None:
            from models.tsvit import TSViTSpatial         # TCM replaces TSViT's temporal encoder
            self.net = TSViTSpatial(img_res=size, patch_size=cfg.tsvit_patch, num_classes=n_classes, slots=cfg.slots,
                                    channels=c)
        elif cfg.backbone == "tsvit":
            from models.tsvit import TSViT
            self.net = TSViT(img_res=size, patch_size=cfg.tsvit_patch, num_classes=n_classes, channels=c)
        else:
            raise ValueError(cfg.backbone)
        self.criterion = criterion

    def forward(self, inputs):
        if self.frontend is not None:
            from models.sps import map_statistics
            x, positions = self.frontend(inputs["x"], inputs["times"], inputs["season"], inputs["gdd"], inputs["valid"])
            if self.set_stats is not None:
                x = map_statistics(self.set_stats, x)
            pad_mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
            doy = torch.remainder(torch.round(positions), 366)            # window anchors (days after 1 January)
        else:
            valid = inputs["valid"].bool()
            x = inputs["x"] * valid[:, :, None, None, None].to(inputs["x"].dtype)
            pad_mask = ~valid
            doy = (inputs["times"][..., 1] - 1.0).clamp(min=0.0)           # day of year, 0-based
        if self.cfg.backbone == "tsvit" and self.frontend is not None:
            logits = self.net(x)
        elif self.cfg.backbone == "tsvit":
            logits = self.net(x, doy, valid=~pad_mask)
        else:
            logits = self.net(x, pad_mask=pad_mask)
        return {"logits": logits}

    def loss(self, outputs, target):
        return self.criterion(outputs["logits"], target)
