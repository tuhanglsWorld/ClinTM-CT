from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.models.swin_transformer import Swin_T_Weights, swin_t


def get_2d_sincos_pos_embed(
    embed_dim: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if embed_dim % 4:
        raise ValueError("embed_dim must be divisible by 4")

    quarter_dim = embed_dim // 4
    omega = torch.arange(quarter_dim, device=device, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / quarter_dim))
    y = torch.arange(height, device=device, dtype=torch.float32)[:, None] * omega
    x = torch.arange(width, device=device, dtype=torch.float32)[:, None] * omega

    y = torch.cat((y.sin(), y.cos()), dim=1)
    x = torch.cat((x.sin(), x.cos()), dim=1)
    y = y[:, None, :].expand(height, width, embed_dim // 2)
    x = x[None, :, :].expand(height, width, embed_dim // 2)
    return torch.cat((y, x), dim=2).reshape(1, height * width, embed_dim).to(dtype)


class VRE(nn.Module):
    """Visual Representation Encoding with a shared Swin-T backbone."""

    def __init__(self, swin_weights: Optional[Swin_T_Weights]):
        super().__init__()
        self.backbone = create_feature_extractor(
            swin_t(weights=swin_weights),
            return_nodes={
                "features.1.1.add_1": "0",
                "features.3.1.add_1": "1",
                "features.5.5.add_1": "2",
                "features.7.1.add_1": "3",
            },
        )

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.backbone(image)


class QATS(nn.Module):
    """Quality-Aware Template Selection for one CT slice."""

    def __init__(self, eta: float):
        super().__init__()
        self.eta = nn.Parameter(torch.tensor(float(eta)))

    @staticmethod
    def _l2n(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x / (x.pow(2).sum(dim=1, keepdim=True).sqrt() + eps)

    def _dual_softmax(self, sim: torch.Tensor) -> torch.Tensor:
        batch, search_h, search_w, template_h, template_w = sim.shape
        sim = sim.reshape(batch, search_h * search_w, template_h * template_w)
        search_probability = F.softmax(
            self.eta * (sim - sim.amax(dim=1, keepdim=True)),
            dim=1,
        )
        template_probability = F.softmax(
            self.eta * (sim - sim.amax(dim=2, keepdim=True)),
            dim=2,
        )
        confidence = torch.sqrt(search_probability * template_probability)
        return confidence.reshape(batch, search_h, search_w, template_h, template_w)

    def quality_aware_matching(
        self,
        search_map: torch.Tensor,
        template_map: torch.Tensor,
    ) -> torch.Tensor:
        search_map = self._l2n(search_map)
        template_map = self._l2n(template_map)
        similarity = torch.einsum("bcij,bckl->bijkl", search_map, template_map)
        return self._dual_softmax(similarity)

    def forward(
        self,
        search_feature: torch.Tensor,
        template_features: torch.Tensor,
        topk: int,
    ) -> torch.Tensor:
        num_templates, _, template_h, template_w = template_features.shape
        search = search_feature.expand(num_templates, -1, -1, -1)
        similarity = self.quality_aware_matching(search, template_features)
        response = similarity.amax(dim=(-1, -2)).unsqueeze(1)
        kernel = response.new_ones((1, 1, template_h, template_w))
        quality_scores = F.conv2d(response, kernel).flatten(1).amax(dim=1)
        return quality_scores.topk(min(topk, num_templates)).indices


class ConvFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or d_model
        self.conv1 = nn.Conv2d(d_model, hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, d_model, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(d_model)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        return x + residual


class TSEM(nn.Module):
    """Template Semantic Enhancement Module."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = ConvFFN(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = feat.shape
        x = feat.flatten(2).permute(0, 2, 1)
        pos = get_2d_sincos_pos_embed(
            channels,
            height,
            width,
            feat.device,
            feat.dtype,
        )
        x_with_pos = x + pos
        attn_out, _ = self.attn(x_with_pos, x_with_pos, x, need_weights=False)
        x = self.norm1(x + attn_out)

        x = x.permute(0, 2, 1).reshape(batch, channels, height, width)
        x = self.ffn(x).flatten(2).permute(0, 2, 1)
        x = self.norm2(x)
        return x.permute(0, 2, 1).reshape(batch, channels, height, width)


class QAFEM(nn.Module):
    """Quality-Aware Feature Enhancement Module."""

    def __init__(
        self,
        in_channels: int,
        reduction: int = 4,
        alpha: float = 8.0,
        tau: float = 0.5,
        init_gamma_fg: float = 0.5,
        init_gamma_bg: float = 0.1,
    ):
        super().__init__()
        hidden = max(in_channels // reduction, 1)
        self.alpha = alpha
        self.tau = tau
        self.expert_fg = self._expert(in_channels, hidden)
        self.expert_bg = self._expert(in_channels, hidden)
        self.gamma_fg = nn.Parameter(torch.tensor(init_gamma_fg, dtype=torch.float32))
        self.gamma_bg = nn.Parameter(torch.tensor(init_gamma_bg, dtype=torch.float32))

    @staticmethod
    def _expert(in_channels: int, hidden: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
        )

    def forward(
        self,
        features: torch.Tensor,
        matching_response: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = features.shape[0]
        response = matching_response.amax(dim=(-1, -2))
        flat = response.flatten(1)
        minimum = flat.amin(dim=1).reshape(batch, 1, 1)
        maximum = flat.amax(dim=1).reshape(batch, 1, 1)
        normalized = (response - minimum) / (maximum - minimum + 1e-6)

        # High- and low-quality attention maps (Eq. 15).
        p_f = torch.sigmoid(self.alpha * (normalized - self.tau)).unsqueeze(1)
        p_b = 1.0 - p_f
        residual = (
            self.gamma_fg * p_f * self.expert_fg(features)
            + self.gamma_bg * p_b * self.expert_bg(features)
        )
        return features + residual, p_f, p_b


class VRD(nn.Module):
    """Visual Representation Decoding with multi-scale skip connections."""

    def __init__(self):
        super().__init__()
        self.up1 = self._upsample_block(768, 192)
        self.up2 = self._upsample_block(384, 96)
        self.up3 = self._upsample_block(192, 96)
        self.final_conv = nn.Sequential(
            nn.Conv2d(96, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )

    @staticmethod
    def _upsample_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )

    def forward(
        self,
        enhanced: torch.Tensor,
        search_feature: torch.Tensor,
        skip_1: torch.Tensor,
        skip_0: torch.Tensor,
    ) -> torch.Tensor:
        features = self.up1(torch.cat((enhanced, search_feature), dim=1))
        features = self.up2(torch.cat((features, skip_1), dim=1))
        features = self.up3(torch.cat((features, skip_0), dim=1))
        return torch.sigmoid(self.final_conv(features))


class CLINTMCT(nn.Module):
    """CLINTM-CT intracranial hemorrhage segmentation model."""

    def __init__(
        self,
        topk: int = 1,
        swin_weights: Optional[Swin_T_Weights] = Swin_T_Weights.IMAGENET1K_V1,
        eta: float = 5.0,
        stage_index: int = 2,
        local_img: int = 64,
        init_gamma_fg: float = 0.5,
        init_gamma_bg: float = 0.1,
    ):
        super().__init__()
        if topk < 1:
            raise ValueError("topk must be at least 1")
        if stage_index != 2:
            raise ValueError("The decoder requires stage_index=2")

        self.stage_index = stage_index
        self.topk = topk
        self.local_img = local_img
        self.vre = VRE(swin_weights)
        self.qats = QATS(eta)
        self.tsem = nn.Sequential(
            *(TSEM(d_model=384, nhead=8, dropout=0.1) for _ in range(4))
        )
        self.qafem = QAFEM(
            in_channels=384,
            init_gamma_fg=init_gamma_fg,
            init_gamma_bg=init_gamma_bg,
        )
        self.vrd = VRD()

    def forward(
        self,
        x_global: torch.Tensor,
        x_local: torch.Tensor,
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        batch, num_templates, channels, height, width = x_local.shape
        templates = x_local.reshape(batch * num_templates, channels, height, width)

        search_pyramid = self.vre(x_global)
        skip_0 = search_pyramid["0"].permute(0, 3, 1, 2)
        skip_1 = search_pyramid["1"].permute(0, 3, 1, 2)
        search_feature = search_pyramid["2"].permute(0, 3, 1, 2)
        template_features = self.vre(templates)["2"].permute(0, 3, 1, 2)
        template_features = template_features.reshape(
            batch, num_templates, *template_features.shape[1:]
        )

        selected_templates = []
        selected_indices = []
        for search, candidates in zip(search_feature, template_features):
            indices = self.qats(search.unsqueeze(0), candidates, self.topk)
            selected_indices.append(indices)
            selected_templates.append(candidates[indices])

        enhanced = search_feature
        for template in torch.stack(selected_templates).unbind(dim=1):
            refined_template = self.tsem(template)
            matching_response = self.qats.quality_aware_matching(
                search_feature, refined_template
            )
            enhanced, _, _ = self.qafem(enhanced, matching_response)

        prediction = self.vrd(enhanced, search_feature, skip_1, skip_0)
        return {
            "pred_masks_up": prediction,
            "selected_template_indices": selected_indices,
        }
