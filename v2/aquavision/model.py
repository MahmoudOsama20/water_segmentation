"""Segmentation models (PyTorch).

v2 model: U-Net with a ResNet-18 encoder whose weights come from self-supervised pretraining on
Landsat 8/9 OLI surface reflectance (SSL4EO-L, Stewart et al., NeurIPS 2023). Those weights take the
7 OLI bands (coastal, blue, green, red, NIR, SWIR1, SWIR2): exactly HLS bands 1-7, in the same order.
The extra input channels (indices, QA flags, DEM, ...) start with zero weights, so at step 0 the
network computes exactly what was pretrained, and learns how much to use the extra channels.
The decoder uses scSE attention (Roy et al., MICCAI 2018): channel + spatial recalibration, the same
idea as the CBAM block in Ezz et al., Sensors 2026.

v1 baseline: a PyTorch port of v1's Keras U-Net (32-256 filters, 512 bottleneck), for like-for-like
comparisons under the same cross-validation.
"""
from __future__ import annotations

import torch
import torch.nn as nn

SSL4EO_OLI_SR_MOCO = {   # TorchGeo v0.5.1 ResNet{18,50}_Weights.LANDSAT_OLI_SR_MOCO
    "resnet18": "https://huggingface.co/torchgeo/ssl4eo_landsat/resolve/main/resnet18_landsat_oli_sr_moco-660e82ed.pth",
    "resnet50": "https://huggingface.co/torchgeo/ssl4eo_landsat/resolve/main/resnet50_landsat_oli_sr_moco-ff580dad.pth",
}
N_PRETRAINED_BANDS = 7


def build_model(arch: str, in_channels: int, pretrained: str | None = None,
                attention: str | None = "scse") -> nn.Module:
    """arch: 'v1_unet' or 'unet_<encoder>' (e.g. unet_resnet18). Output: logits (N, 1, H, W)."""
    if arch == "v1_unet":
        return V1UNet(in_channels)
    if arch.startswith("unet_"):
        import segmentation_models_pytorch as smp
        encoder = arch[len("unet_"):]
        model = smp.Unet(encoder_name=encoder, encoder_weights=None, in_channels=in_channels,
                         classes=1, decoder_attention_type=attention)
        if pretrained == "ssl4eo_oli_sr":
            load_ssl4eo_encoder(model.encoder, encoder, in_channels)
        elif pretrained not in (None, "none"):
            raise ValueError(f"unknown pretrained weights {pretrained!r}")
        return model
    raise ValueError(f"unknown arch {arch!r}")


def load_ssl4eo_encoder(encoder: nn.Module, name: str, in_channels: int, verbose: bool = True) -> None:
    """Load SSL4EO-L Landsat OLI SR weights into a segmentation-models-pytorch ResNet encoder."""
    if name not in SSL4EO_OLI_SR_MOCO:
        raise ValueError(f"no SSL4EO-L OLI SR weights for {name}; choose from {list(SSL4EO_OLI_SR_MOCO)}")
    sd = torch.hub.load_state_dict_from_url(SSL4EO_OLI_SR_MOCO[name], map_location="cpu",
                                            progress=verbose, check_hash=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", "", 1): v for k, v in sd.items() if not k.startswith("fc.")}
    w = sd["conv1.weight"]
    if w.shape[1] != N_PRETRAINED_BANDS:
        raise RuntimeError(f"expected {N_PRETRAINED_BANDS}-band stem, got {tuple(w.shape)}")
    if in_channels < N_PRETRAINED_BANDS:
        raise ValueError("the first 7 input channels must be the 7 HLS reflectance bands")
    stem = torch.zeros((w.shape[0], in_channels, *w.shape[2:]), dtype=w.dtype)
    stem[:, :N_PRETRAINED_BANDS] = w
    sd["conv1.weight"] = stem
    # Call nn.Module's loader directly: some segmentation-models-pytorch versions override
    # load_state_dict on the encoder without returning the missing/unexpected key report.
    missing, unexpected = nn.Module.load_state_dict(encoder, sd, strict=False)
    missing = [k for k in missing if not k.startswith("fc.")]
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing[:8]} unexpected={list(unexpected)[:8]}")
    if verbose:
        print(f"loaded SSL4EO-L OLI SR MoCo weights into {name} ({len(sd)} tensors); "
              f"{in_channels - N_PRETRAINED_BANDS} extra input channels start at zero")


class _DoubleConv(nn.Sequential):
    def __init__(self, cin: int, cout: int, drop: float = 0.0):
        layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        if drop > 0:
            layers.append(nn.Dropout(drop))
        super().__init__(*layers)


class V1UNet(nn.Module):
    """PyTorch port of v1's Keras U-Net (same widths, dropout and transposed-conv upsampling)."""

    def __init__(self, in_channels: int, widths=(32, 64, 128, 256), bottleneck: int = 512,
                 drops=(0.1, 0.1, 0.2, 0.2), bottleneck_drop: float = 0.3):
        super().__init__()
        self.down = nn.ModuleList()
        c = in_channels
        for w, d in zip(widths, drops):
            self.down.append(_DoubleConv(c, w, d))
            c = w
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _DoubleConv(c, bottleneck, bottleneck_drop)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        c = bottleneck
        for w in reversed(widths):
            self.up.append(nn.ConvTranspose2d(c, w, 2, stride=2))
            self.dec.append(_DoubleConv(2 * w, w))
            c = w
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
