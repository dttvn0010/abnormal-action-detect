import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from torch.nn.modules.utils import _ntuple, _triple
from torch import Tensor
from typing import Dict, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# Lightweight ConvModule replacement
# ---------------------------------------------------------------------------

class ConvModule(nn.Module):
    """Conv3d optionally followed by BatchNorm3d and ReLU.

    Attributes:
        conv (nn.Conv3d): the wrapped convolution layer.
        bn   (nn.BatchNorm3d | None): the wrapped BN layer (also aliased as
             ``norm`` for compatibility with inflate-weight helpers).
        relu (nn.ReLU | None): optional activation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        with_bn: bool = True,
        bn_eps: float = 1e-5,
        with_relu: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            dilation=dilation, groups=groups, bias=bias,
        )
        self.bn = nn.BatchNorm3d(out_channels, eps=bn_eps) if with_bn else None
        #self.norm = self.bn          # alias used by inflate-weight helpers
        self.relu = nn.ReLU(inplace=True) if with_relu else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


# ---------------------------------------------------------------------------
# Bottleneck3d
# ---------------------------------------------------------------------------

class Bottleneck3d(nn.Module):
    """3-D Bottleneck residual block (expansion=4).

    Args:
        inplanes (int): Input channels.
        planes (int): Branch channels.
        spatial_stride (int): Spatial stride in conv2. Default: 1.
        temporal_stride (int): Temporal stride in conv2. Default: 1.
        dilation (int): Dilation for conv2. Default: 1.
        downsample (nn.Module | None): Optional downsampling branch.
        style (str): ``'pytorch'`` (stride in 3x3) or ``'caffe'`` (stride in
            1x1). Default: ``'pytorch'``.
        inflate (bool): Whether to use 3-D (inflated) kernels. Default: True.
        inflate_style (str): ``'3x1x1'`` or ``'3x3x3'``. Default: ``'3x1x1'``.
        non_local (bool): Unused; kept for API compatibility. Default: False.
        non_local_cfg (dict): Unused. Default: ``dict()``.
        conv_cfg (dict): Kept for API compatibility. Default: ``dict()``.
        norm_cfg (dict): Used only to extract ``eps``. Default: ``dict()``.
        act_cfg (dict): Unused; activation is always ReLU. Default: ``dict()``.
        with_cp (bool): Use gradient checkpointing. Default: False.
    """

    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        spatial_stride: int = 1,
        temporal_stride: int = 1,
        dilation: int = 1,
        downsample: Optional[nn.Module] = None,
        style: str = 'pytorch',
        inflate: bool = True,
        inflate_style: str = '3x1x1',
        non_local: bool = False,
        non_local_cfg: Dict = dict(),
        conv_cfg: Dict = dict(),
        norm_cfg: Dict = dict(),
        act_cfg: Dict = dict(),
        with_cp: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        assert style in ('pytorch', 'caffe')
        assert inflate_style in ('3x1x1', '3x3x3')

        self.inplanes = inplanes
        self.planes = planes
        self.spatial_stride = spatial_stride
        self.temporal_stride = temporal_stride
        self.dilation = dilation
        self.style = style
        self.inflate = inflate
        self.inflate_style = inflate_style
        self.with_cp = with_cp
        # Store cfg dicts so subclasses can read them
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        bn_eps: float = norm_cfg.get('eps', 1e-5) if norm_cfg else 1e-5

        if self.style == 'pytorch':
            self.conv1_stride_s = 1
            self.conv2_stride_s = spatial_stride
            self.conv1_stride_t = 1
            self.conv2_stride_t = temporal_stride
        else:
            self.conv1_stride_s = spatial_stride
            self.conv2_stride_s = 1
            self.conv1_stride_t = temporal_stride
            self.conv2_stride_t = 1

        if self.inflate:
            if inflate_style == '3x1x1':
                conv1_kernel_size = (3, 1, 1)
                conv1_padding = (1, 0, 0)
                conv2_kernel_size = (1, 3, 3)
                conv2_padding = (0, dilation, dilation)
            else:  # 3x3x3
                conv1_kernel_size = (1, 1, 1)
                conv1_padding = (0, 0, 0)
                conv2_kernel_size = (3, 3, 3)
                conv2_padding = (1, dilation, dilation)
        else:
            conv1_kernel_size = (1, 1, 1)
            conv1_padding = (0, 0, 0)
            conv2_kernel_size = (1, 3, 3)
            conv2_padding = (0, dilation, dilation)

        self.conv1 = ConvModule(
            inplanes, planes, conv1_kernel_size,
            stride=(self.conv1_stride_t, self.conv1_stride_s, self.conv1_stride_s),
            padding=conv1_padding,
            bias=False, with_bn=True, bn_eps=bn_eps, with_relu=True,
        )

        self.conv2 = ConvModule(
            planes, planes, conv2_kernel_size,
            stride=(self.conv2_stride_t, self.conv2_stride_s, self.conv2_stride_s),
            padding=conv2_padding,
            dilation=(1, dilation, dilation),
            bias=False, with_bn=True, bn_eps=bn_eps, with_relu=True,
        )

        self.conv3 = ConvModule(
            planes, planes * self.expansion, 1,
            bias=False, with_bn=True, bn_eps=bn_eps, with_relu=False,
        )

        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def _inner_forward(x: torch.Tensor) -> torch.Tensor:
            identity = x
            out = self.conv1(x)
            out = self.conv2(out)
            out = self.conv3(out)
            if self.downsample is not None:
                identity = self.downsample(x)
            return out + identity

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)
        return self.relu(out)


# ---------------------------------------------------------------------------
# CSNBottleneck3d
# ---------------------------------------------------------------------------

class CSNBottleneck3d(Bottleneck3d):
    """Channel-Separated Bottleneck Block.

    Proposed in *Video Classification with Channel-Separated Convolutional
    Networks* (https://arxiv.org/pdf/1711.11248.pdf).

    Args:
        inplanes (int): Input channels.
        planes (int): Branch channels.
        bottleneck_mode (str): ``'ip'`` (Interaction-Preserved) replaces conv2
            with a 1x1x1 conv followed by a depthwise 3-D conv; ``'ir'``
            (Interaction-Reduced) replaces conv2 with a depthwise 3-D conv
            only. Default: ``'ir'``.
        *args, **kwargs: Forwarded to :class:`Bottleneck3d`.
    """

    def __init__(
        self,
        inplanes: int,
        planes: int,
        *args,
        bottleneck_mode: str = 'ir',
        **kwargs,
    ) -> None:
        super().__init__(inplanes, planes, *args, **kwargs)
        self.bottleneck_mode = bottleneck_mode

        bn_eps: float = self.norm_cfg.get('eps', 1e-5) if self.norm_cfg else 1e-5

        # Read conv2 parameters set by Bottleneck3d.__init__
        conv2_kernel_size = self.conv2.conv.kernel_size
        conv2_stride      = self.conv2.conv.stride
        conv2_padding     = self.conv2.conv.padding
        conv2_dilation    = self.conv2.conv.dilation
        conv2_bias        = self.conv2.conv.bias is not None

        # Build the channel-separated conv2 replacement
        conv2_modules: List[nn.Module] = []

        if self.bottleneck_mode == 'ip':
            # 1x1x1 pointwise conv (no activation)
            conv2_modules.append(
                ConvModule(
                    planes, planes, 1,
                    stride=1,
                    bias=False,
                    with_bn=True, bn_eps=bn_eps, with_relu=False,
                )
            )

        # Depthwise 3-D conv (with activation)
        conv2_modules.append(
            ConvModule(
                planes, planes, conv2_kernel_size,
                stride=conv2_stride,
                padding=conv2_padding,
                dilation=conv2_dilation,
                bias=conv2_bias,
                groups=planes,
                with_bn=True, bn_eps=bn_eps, with_relu=True,
            )
        )

        self.conv2 = nn.Sequential(*conv2_modules)


# ---------------------------------------------------------------------------
# ResNet3d (pure PyTorch base)
# ---------------------------------------------------------------------------

class ResNet3d(nn.Module):
    """3-D ResNet backbone (pure PyTorch, no mmcv/mmengine).

    Args:
        depth (int): Network depth — one of {50, 101, 152}.
        pretrained (str | None): Path to a pretrained checkpoint.
        stage_blocks (tuple | None): Per-stage block counts override.
        pretrained2d (bool): If True, inflate 2-D weights; otherwise load 3-D
            weights directly. Default: True.
        in_channels (int): Number of input channels. Default: 3.
        num_stages (int): Number of res-stages (1-4). Default: 4.
        base_channels (int): Stem output channels. Default: 64.
        out_indices (Sequence[int]): Stage indices whose output is returned.
        spatial_strides (Sequence[int]): Spatial stride per stage.
        temporal_strides (Sequence[int]): Temporal stride per stage.
        dilations (Sequence[int]): Dilation per stage.
        conv1_kernel (Sequence[int]): Stem conv kernel. Default: (3,7,7).
        conv1_stride_s (int): Stem conv spatial stride. Default: 2.
        conv1_stride_t (int): Stem conv temporal stride. Default: 1.
        pool1_stride_s (int): Pool1 spatial stride. Default: 2.
        pool1_stride_t (int): Pool1 temporal stride. Default: 1.
        with_pool1 (bool): Apply pool1 after stem. Default: True.
        with_pool2 (bool): Apply pool2 after layer1. Default: True.
        style (str): ``'pytorch'`` or ``'caffe'``. Default: ``'pytorch'``.
        frozen_stages (int): Freeze up to this stage (-1 = none). Default: -1.
        inflate (Sequence[int]): Per-stage inflate flag. Default: (1,1,1,1).
        inflate_style (str): ``'3x1x1'`` or ``'3x3x3'``. Default: ``'3x1x1'``.
        conv_cfg (dict): Passed through to blocks. Default: ``dict()``.
        norm_cfg (dict): Used to extract BN eps and passed to blocks.
        act_cfg (dict): Passed through to blocks.
        norm_eval (bool): Keep BN in eval mode during training. Default: False.
        with_cp (bool): Gradient checkpointing. Default: False.
        non_local (Sequence[int]): Non-local flags per stage. Default: all 0.
        non_local_cfg (dict): Non-local config. Default: ``dict()``.
        zero_init_residual (bool): Zero-init last BN of each residual branch.
            Default: True.
    """

    arch_settings: Dict = {
        50:  (Bottleneck3d, (3,  4,  6,  3)),
        101: (Bottleneck3d, (3,  4, 23,  3)),
        152: (Bottleneck3d, (3,  8, 36,  3)),
    }

    def __init__(
        self,
        depth: int = 50,
        pretrained: Optional[str] = None,
        stage_blocks: Optional[Tuple] = None,
        pretrained2d: bool = True,
        in_channels: int = 3,
        num_stages: int = 4,
        base_channels: int = 64,
        out_indices: Sequence[int] = (3,),
        spatial_strides: Sequence[int] = (1, 2, 2, 2),
        temporal_strides: Sequence[int] = (1, 1, 1, 1),
        dilations: Sequence[int] = (1, 1, 1, 1),
        conv1_kernel: Sequence[int] = (3, 7, 7),
        conv1_stride_s: int = 2,
        conv1_stride_t: int = 1,
        pool1_stride_s: int = 2,
        pool1_stride_t: int = 1,
        with_pool1: bool = True,
        with_pool2: bool = True,
        style: str = 'pytorch',
        frozen_stages: int = -1,
        inflate: Sequence[int] = (1, 1, 1, 1),
        inflate_style: str = '3x1x1',
        conv_cfg: Dict = dict(),
        norm_cfg: Dict = dict(type='BN3d', requires_grad=True),
        act_cfg: Dict = dict(type='ReLU', inplace=True),
        norm_eval: bool = False,
        with_cp: bool = False,
        non_local: Sequence[int] = (0, 0, 0, 0),
        non_local_cfg: Dict = dict(),
        zero_init_residual: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()

        if depth not in self.arch_settings:
            raise KeyError(f'Invalid depth {depth} for ResNet3d. '
                           f'Choose from {list(self.arch_settings.keys())}.')

        self.depth = depth
        self.pretrained = pretrained
        self.pretrained2d = pretrained2d
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert 1 <= num_stages <= 4
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.spatial_strides = spatial_strides
        self.temporal_strides = temporal_strides
        self.dilations = dilations
        assert (len(spatial_strides) == len(temporal_strides)
                == len(dilations) == num_stages)

        self.conv1_kernel = conv1_kernel
        self.conv1_stride_s = conv1_stride_s
        self.conv1_stride_t = conv1_stride_t
        self.pool1_stride_s = pool1_stride_s
        self.pool1_stride_t = pool1_stride_t
        self.with_pool1 = with_pool1
        self.with_pool2 = with_pool2
        self.style = style
        self.frozen_stages = frozen_stages
        self.stage_inflations = _ntuple(num_stages)(inflate)
        self.non_local_stages = _ntuple(num_stages)(non_local)
        self.inflate_style = inflate_style
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.norm_eval = norm_eval
        self.with_cp = with_cp
        self.zero_init_residual = zero_init_residual
        self.non_local_cfg = non_local_cfg

        self.block, default_stage_blocks = self.arch_settings[depth]
        self.stage_blocks = (
            stage_blocks if stage_blocks is not None
            else default_stage_blocks[:num_stages]
        )
        self.inplanes = self.base_channels

        self._make_stem_layer()

        self.res_layers: List[str] = []
        for i, num_blocks in enumerate(self.stage_blocks):
            planes = self.base_channels * 2 ** i
            res_layer = self.make_res_layer(
                self.block,
                self.inplanes,
                planes,
                num_blocks,
                spatial_stride=spatial_strides[i],
                temporal_stride=temporal_strides[i],
                dilation=dilations[i],
                style=self.style,
                norm_cfg=self.norm_cfg,
                conv_cfg=self.conv_cfg,
                act_cfg=self.act_cfg,
                non_local=self.non_local_stages[i],
                non_local_cfg=self.non_local_cfg,
                inflate=self.stage_inflations[i],
                inflate_style=self.inflate_style,
                with_cp=with_cp,
                **kwargs,
            )
            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        self.feat_dim = (
            self.block.expansion
            * self.base_channels
            * 2 ** (len(self.stage_blocks) - 1)
        )

    # ------------------------------------------------------------------
    # Stem
    # ------------------------------------------------------------------

    def _make_stem_layer(self) -> None:
        bn_eps: float = self.norm_cfg.get('eps', 1e-5) if self.norm_cfg else 1e-5
        self.conv1 = ConvModule(
            self.in_channels,
            self.base_channels,
            kernel_size=self.conv1_kernel,
            stride=(self.conv1_stride_t, self.conv1_stride_s, self.conv1_stride_s),
            padding=tuple((k - 1) // 2 for k in _triple(self.conv1_kernel)),
            bias=False, with_bn=True, bn_eps=bn_eps, with_relu=True,
        )
        self.maxpool = nn.MaxPool3d(
            kernel_size=(1, 3, 3),
            stride=(self.pool1_stride_t, self.pool1_stride_s, self.pool1_stride_s),
            padding=(0, 1, 1),
        )
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 1, 1), stride=(2, 1, 1))

    # ------------------------------------------------------------------
    # Build residual layer
    # ------------------------------------------------------------------

    @staticmethod
    def make_res_layer(
        block: type,
        inplanes: int,
        planes: int,
        blocks: int,
        spatial_stride: Union[int, Sequence[int]] = 1,
        temporal_stride: Union[int, Sequence[int]] = 1,
        dilation: int = 1,
        style: str = 'pytorch',
        inflate: Union[int, Sequence[int]] = 1,
        inflate_style: str = '3x1x1',
        non_local: Union[int, Sequence[int]] = 0,
        non_local_cfg: Dict = dict(),
        norm_cfg: Optional[Dict] = None,
        act_cfg: Optional[Dict] = None,
        conv_cfg: Optional[Dict] = None,
        with_cp: bool = False,
        **kwargs,
    ) -> nn.Module:
        inflate_seq = (inflate if not isinstance(inflate, int)
                       else (inflate,) * blocks)
        non_local_seq = (non_local if not isinstance(non_local, int)
                         else (non_local,) * blocks)
        assert len(inflate_seq) == blocks and len(non_local_seq) == blocks

        bn_eps: float = norm_cfg.get('eps', 1e-5) if norm_cfg else 1e-5

        downsample: Optional[nn.Module] = None
        if spatial_stride != 1 or inplanes != planes * block.expansion:
            downsample = ConvModule(
                inplanes, planes * block.expansion, 1,
                stride=(temporal_stride, spatial_stride, spatial_stride),
                bias=False, with_bn=True, bn_eps=bn_eps, with_relu=False,
            )

        layers: List[nn.Module] = [
            block(
                inplanes, planes,
                spatial_stride=spatial_stride,
                temporal_stride=temporal_stride,
                dilation=dilation,
                downsample=downsample,
                style=style,
                inflate=(inflate_seq[0] == 1),
                inflate_style=inflate_style,
                non_local=(non_local_seq[0] == 1),
                non_local_cfg=non_local_cfg,
                norm_cfg=norm_cfg,
                conv_cfg=conv_cfg,
                act_cfg=act_cfg,
                with_cp=with_cp,
                **kwargs,
            )
        ]
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(
                block(
                    inplanes, planes,
                    spatial_stride=1,
                    temporal_stride=1,
                    dilation=dilation,
                    style=style,
                    inflate=(inflate_seq[i] == 1),
                    inflate_style=inflate_style,
                    non_local=(non_local_seq[i] == 1),
                    non_local_cfg=non_local_cfg,
                    norm_cfg=norm_cfg,
                    conv_cfg=conv_cfg,
                    act_cfg=act_cfg,
                    with_cp=with_cp,
                    **kwargs,
                )
            )

        return nn.Sequential(*layers)

    def forward(
        self, x: torch.Tensor
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        x = self.conv1(x)
        if self.with_pool1:
            x = self.maxpool(x)
        outs: List[torch.Tensor] = []
        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            x = res_layer(x)
            if i == 0 and self.with_pool2:
                x = self.pool2(x)
            if i in self.out_indices:
                outs.append(x)
        return outs[0] if len(outs) == 1 else tuple(outs)

# ---------------------------------------------------------------------------
# ResNet3dCSN
# ---------------------------------------------------------------------------

class ResNet3dCSN(ResNet3d):
    """ResNet backbone for Channel-Separated Networks (CSN).

    Args:
        depth (int): Network depth — one of {50, 101, 152}.
        pretrained (str | None): Path to pretrained checkpoint.
        temporal_strides (tuple[int]): Temporal strides per stage.
            Default: (1, 2, 2, 2).
        conv1_kernel (tuple[int]): Stem conv kernel. Default: (3, 7, 7).
        conv1_stride_t (int): Stem conv temporal stride. Default: 1.
        pool1_stride_t (int): Pool1 temporal stride. Default: 1.
        norm_cfg (dict): BN config; ``eps`` is forwarded to all BN layers.
            Default: ``dict(type='BN3d', requires_grad=True, eps=1e-3)``.
        inflate_style (str): ``'3x3x3'`` or ``'3x1x1'``. Default: ``'3x3x3'``.
        bottleneck_mode (str): ``'ip'`` or ``'ir'``. Default: ``'ir'``.
        bn_frozen (bool): Freeze BN parameters in training mode. Default: False.
        **kwargs: Extra keyword arguments forwarded to :class:`ResNet3d`.
    """

    def __init__(
        self,
        depth: int,
        pretrained: Optional[str],
        temporal_strides: Tuple[int, ...] = (1, 2, 2, 2),
        conv1_kernel: Tuple[int, ...] = (3, 7, 7),
        conv1_stride_t: int = 1,
        pool1_stride_t: int = 1,
        norm_cfg: Dict = dict(type='BN3d', requires_grad=True, eps=1e-3),
        inflate_style: str = '3x3x3',
        bottleneck_mode: str = 'ir',
        bn_frozen: bool = False,
        **kwargs,
    ) -> None:
        # Override arch_settings before super().__init__ so ResNet3d picks
        # up CSNBottleneck3d blocks instead of plain Bottleneck3d.
        self.arch_settings = {
            50:  (CSNBottleneck3d, (3,  4,  6,  3)),
            101: (CSNBottleneck3d, (3,  4, 23,  3)),
            152: (CSNBottleneck3d, (3,  8, 36,  3)),
        }
        if bottleneck_mode not in ('ip', 'ir'):
            raise ValueError(
                f'bottleneck_mode must be "ip" or "ir", got "{bottleneck_mode}".')
        self.bn_frozen = bn_frozen

        super().__init__(
            depth,
            pretrained,
            temporal_strides=temporal_strides,
            conv1_kernel=conv1_kernel,
            conv1_stride_t=conv1_stride_t,
            pool1_stride_t=pool1_stride_t,
            norm_cfg=norm_cfg,
            inflate_style=inflate_style,
            bottleneck_mode=bottleneck_mode,
            **kwargs,
        )

class I3DHead(nn.Module):
    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 spatial_type: str = 'avg',
                 dropout_ratio: float = 0.5,
                 init_std: float = 0.01,
                 ) -> None:
        super().__init__()

        if dropout_ratio != 0:
            self.dropout = nn.Dropout(p=dropout_ratio)
        else:
            self.dropout = None

        self.fc_cls = nn.Linear(in_channels, num_classes)

        if spatial_type == 'avg':
            # use `nn.AdaptiveAvgPool3d` to adaptively match the in_channels.
            self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        else:
            self.avg_pool = None

        nn.init.normal_(self.fc_cls.weight, std=init_std)

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        """Defines the computation performed at every call.

        Args:
            x (Tensor): The input data.

        Returns:
            Tensor: The classification scores for input samples.
        """
        # [N, in_channels, 4, 7, 7]
        if self.avg_pool is not None:
            x = self.avg_pool(x)
        # [N, in_channels, 1, 1, 1]
        if self.dropout is not None:
            x = self.dropout(x)
        # [N, in_channels, 1, 1, 1]
        x = x.view(x.shape[0], -1)
        # [N, in_channels]
        cls_score = self.fc_cls(x)
        # [N, num_classes]
        return cls_score

class Model(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.backbone = ResNet3dCSN(
            pretrained2d=False,
            pretrained=None,
            depth=152,
            with_pool2=False,
            bottleneck_mode='ir',
            norm_eval=False,
            zero_init_residual=False
        )
        self.cls_head = I3DHead(num_classes=num_classes, in_channels=self.backbone.feat_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.backbone(x)
        x = self.cls_head(x)
        return x






