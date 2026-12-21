import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.models.layers import DropPath, trunc_normal_

stages = [
        'resnet50_baseline',
        'resnet50_macro_ratio',
        'resnet50_macro_stem',
        'resnet50_resnextify',
        'convnext_inverted',
        'convnext_roadmap_k7', 
        'convnext_phase5_large_kernel',
        'convnext_micro_gelu',
        'convnext_micro_fewer_acts',
        'convnext_micro_fewer_norms',
        'convnext_tiny'
    ]

class ResNetBottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None, 
                 groups=1, base_width=64, drop_path=0.):
        super().__init__()
        
        # Depthwise convolution uses one group per channel without expanding the width.
        if groups == planes:
            width = planes
        else:
            width = int(planes * (base_width / 64.)) * groups
        
        self.conv1 = nn.Conv2d(inplanes, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=stride,
                               padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()


    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.drop_path(out) + identity
        out = self.relu(out)
        return out

class InvertedBottleneck(nn.Module):
    def __init__(self, in_chs, out_chs, stride=1, drop_path=0.):
        super().__init__()
        expansion_ratio = 4
        hidden_chs = int(in_chs * expansion_ratio)
        
        # 1. PW (Expansion)
        self.pwconv1 = nn.Conv2d(in_chs, hidden_chs, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_chs)
        
        # 2. DW
        self.dwconv = nn.Conv2d(hidden_chs, hidden_chs, kernel_size=3, stride=stride, 
                                padding=1, groups=hidden_chs, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_chs)
        
        # 3. PW (Compression)
        self.pwconv2 = nn.Conv2d(hidden_chs, out_chs, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_chs)
        
        self.act = nn.GELU() # Inverted with GELU
        
        self.shortcut = nn.Sequential()
        if stride > 1 or in_chs != out_chs:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_chs, out_chs, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_chs)
            )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.pwconv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.dwconv(x)
        x = self.bn2(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.bn3(x)
        x = self.shortcut(input) + self.drop_path(x)
        return x

class RoadmapResNet(nn.Module):
    """
    Phase 1 (Ratio), Phase 2 (Stem), Phase 3 (ResNeXt), Phase 4 (Inverted)
    """
    def __init__(self, layers=[3, 3, 9, 3], dims=[64, 128, 256, 512], 
                 stem_type='standard', block_type='bottleneck', use_dw=False,
                 drop_path_rate=0., num_classes=1000):
        super().__init__()
        
        # --- Stem Design ---
        if stem_type == 'standard':
            self.inplanes = 64
            self.stem = nn.Sequential(
                nn.Conv2d(3, self.inplanes, 7, 2, 3, bias=False),
                nn.BatchNorm2d(self.inplanes),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, 2, 1)
            )
        elif stem_type == 'patchify':
            self.inplanes = dims[0] # normal 96
            self.stem = nn.Sequential(
                nn.Conv2d(3, self.inplanes, 4, 4, bias=False),
                nn.BatchNorm2d(self.inplanes),
                nn.GELU()
            )
        
        # --- Stages ---
        self.layers = []
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(layers))]
        cur = 0
        
        for i in range(4):
            stride = 1 if i == 0 else 2
            
            if block_type == 'bottleneck':
                # ResNeXt-ify logic: groups = width
                groups = dims[i] if use_dw else 1 
                layer = self._make_resnet_layer(
                    ResNetBottleneck, planes=dims[i], blocks=layers[i], 
                    stride=stride, groups=groups, dp_rates=dp_rates[cur:cur+layers[i]]
                )
                self.inplanes = dims[i] * ResNetBottleneck.expansion
            
            elif block_type == 'inverted':
                # Inverted Logic
                out_chs = dims[i]
                layer = self._make_inverted_layer(
                    in_chs=self.inplanes, out_chs=out_chs, blocks=layers[i], 
                    stride=stride, dp_rates=dp_rates[cur:cur+layers[i]]
                )
                self.inplanes = out_chs
            
            cur += layers[i]
            self.layers.append(layer)
            
        self.stages = nn.Sequential(*self.layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.inplanes, num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def _make_resnet_layer(self, block, planes, blocks, stride, groups, dp_rates):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, groups=groups, drop_path=dp_rates[0]))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=groups, drop_path=dp_rates[i]))
        return nn.Sequential(*layers)

    def _make_inverted_layer(self, in_chs, out_chs, blocks, stride, dp_rates):
        layers = []
        layers.append(InvertedBottleneck(in_chs, out_chs, stride, drop_path=dp_rates[0]))
        for i in range(1, blocks):
            layers.append(InvertedBottleneck(out_chs, out_chs, stride=1, drop_path=dp_rates[i]))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class ConvNeXtBlock(nn.Module):
    """ Modern Block: DW(Up) -> Norm -> PW -> Act -> PW """
    def __init__(self, dim, kernel_size=7, drop_path=0., layer_scale_init_value=1e-6,
                 use_gelu=True, use_ln=True):
        super().__init__()
        # 1. Depthwise Conv (Spatial)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size//2, groups=dim)
        
        # 2. Norm (BN -> LN)
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first") if use_ln else nn.BatchNorm2d(dim)

        # 3. PW Conv 1 (Channel Expansion)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, kernel_size=1) 
        
        # 4. Act (ReLU -> GELU)
        self.act = nn.GELU() if use_gelu else nn.ReLU()
        
        # 5. PW Conv 2 (Channel Compression)
        self.pwconv2 = nn.Conv2d(4 * dim, dim, kernel_size=1)

        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim, 1, 1)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = input + self.drop_path(x)
        return x

class ConvNeXtRoadmap(nn.Module):
    def __init__(self, in_chans=3, num_classes=1000, 
                 depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], 
                 kernel_sizes=7, drop_path_rate=0., layer_scale_init_value=1e-6,
                 use_gelu=True, use_ln=True):
        super().__init__()

        # --- Separate Downsample Layers ---
        self.downsample_layers = nn.ModuleList() 
        
        # Stem
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first") if use_ln else nn.BatchNorm2d(dims[0])
        )
        self.downsample_layers.append(stem)
        
        # Intermediate Downsamples
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first") if use_ln else nn.BatchNorm2d(dims[i]),
                nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        # --- Stages ---
        self.stages = nn.ModuleList() 
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        cur = 0
        
        if isinstance(kernel_sizes, int): kernel_sizes = [kernel_sizes] * 4
            
        for i in range(4):
            stage = nn.Sequential(
                *[ConvNeXtBlock(dim=dims[i], 
                                kernel_size=kernel_sizes[i],
                                drop_path=dp_rates[cur + j], 
                                layer_scale_init_value=layer_scale_init_value,
                                use_gelu=use_gelu, use_ln=use_ln)
                  for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = LayerNorm(dims[-1], eps=1e-6, data_format="channels_first") if use_ln else nn.BatchNorm2d(dims[-1])
        self.head = nn.Linear(dims[-1], num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            
        x = self.norm(x)
            
        return x.mean([-2, -1])

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x

def create_model(model_name, pretrained=False, num_classes=1000, 
                 drop_path_rate=0., layer_scale_init_value=1e-6, head_init_scale=1.0, **kwargs):
    
    # 0. Baseline (timm)
    if model_name == 'resnet50_baseline':
        return timm.create_model('resnet50', pretrained=pretrained, num_classes=num_classes, 
                                 drop_path_rate=drop_path_rate)

    # 1. Macro Ratio (3,3,9,3)
    elif model_name == 'resnet50_macro_ratio':
        return RoadmapResNet(layers=[3, 3, 9, 3], dims=[64, 128, 256, 512],
                             stem_type='standard', block_type='bottleneck', 
                             drop_path_rate=drop_path_rate, num_classes=num_classes)

    # 2. Macro Stem (Patchify)
    elif model_name == 'resnet50_macro_stem':
        return RoadmapResNet(layers=[3, 3, 9, 3], dims=[64, 128, 256, 512],
                             stem_type='patchify', block_type='bottleneck',
                             drop_path_rate=drop_path_rate, num_classes=num_classes)
    
    # 3. ResNeXt-ify (DW Conv + Width 96)
    elif model_name == 'resnet50_resnextify':
        return RoadmapResNet(layers=[3, 3, 9, 3], dims=[96, 192, 384, 768],
                             stem_type='patchify', block_type='bottleneck', use_dw=True,
                             drop_path_rate=drop_path_rate, num_classes=num_classes)
    
    # 4. Inverted Bottleneck (Structure Change)
    elif model_name == 'convnext_inverted':
        return RoadmapResNet(layers=[3, 3, 9, 3], dims=[96, 192, 384, 768],
                             stem_type='patchify', block_type='inverted',
                             drop_path_rate=drop_path_rate, num_classes=num_classes)
    
    # 5. Large Kernel / Roadmap (Separate Downsampling)
    # convnext_roadmap_k7, convnext_roadmap_k11,...
    elif 'convnext_roadmap' in model_name:
        k_size = 7
        if '_k' in model_name:
            import re
            match = re.search(r'_k(\d+)', model_name)
            if match: k_size = int(match.group(1))
            
        use_micro = ('micro' in model_name) or ('final' in model_name)
        
        print(f"Creating Roadmap Model: Kernel={k_size}, MicroDesign={use_micro}")
        return ConvNeXtRoadmap(kernel_sizes=k_size, 
                               drop_path_rate=drop_path_rate,
                               layer_scale_init_value=layer_scale_init_value,
                               use_gelu=use_micro, use_ln=use_micro,
                               num_classes=num_classes)
    
    else:
        return create_micro_model(model_name=model_name, num_classes=num_classes, drop_path_rate=drop_path_rate, **kwargs)
    

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

class RefactoredConvNeXtBlock(nn.Module):
    def __init__(self, dim, kernel_size=7, drop_path=0., layer_scale_init_value=1e-6,
                 act_layer=nn.GELU, norm_layer=LayerNorm, 
                 fewer_acts=True, fewer_norms=True):
        super().__init__()
        
        self.fewer_acts = fewer_acts
        self.fewer_norms = fewer_norms
        self.use_bn = (norm_layer == nn.BatchNorm2d)
        
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size//2, groups=dim)
        
        
        if self.use_bn:
            self.norm1 = norm_layer(dim) if not fewer_norms else nn.Identity()
            self.norm2 = norm_layer(dim) 
            self.norm3 = norm_layer(dim) if not fewer_norms else nn.Identity()
        else:
            self.norm1 = norm_layer(dim, data_format="channels_last") if not fewer_norms else nn.Identity()
            self.norm2 = norm_layer(dim, data_format="channels_last")
            self.norm3 = norm_layer(dim, data_format="channels_last") if not fewer_norms else nn.Identity()
            
        self.pwconv1 = nn.Linear(dim, 4 * dim) 
        self.pwconv2 = nn.Linear(4 * dim, dim)
        
        self.act1 = act_layer() if not fewer_acts else nn.Identity()
        self.act2 = act_layer()
        self.act3 = act_layer() if not fewer_acts else nn.Identity()
        
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        
        x = self.dwconv(x)
        
        if not self.fewer_norms and self.use_bn: x = self.norm1(x)
        if not self.fewer_acts: x = self.act1(x)

        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        
        # Early Micro: LN after DW (if not BN)
        if not self.fewer_norms and not self.use_bn: x = self.norm1(x)

        # --- Step 3: Main Block Body ---
        
        if not self.use_bn: 
            x = self.norm2(x)
        else:
            x = x.permute(0, 3, 1, 2) # -> NCHW
            x = self.norm2(x)
            x = x.permute(0, 2, 3, 1) # -> NHWC
        
        x = self.pwconv1(x)
        x = self.act2(x)
        
        x = self.pwconv2(x)
        
        if not self.fewer_acts: x = self.act3(x)
        if not self.fewer_norms:
            if not self.use_bn: x = self.norm3(x)
            
        if self.gamma is not None:
            x = self.gamma * x
            
        x = x.permute(0, 3, 1, 2)

        x = input + self.drop_path(x)
        return x
    
class ConvNeXtRoadmapMicro(nn.Module):
    def __init__(self, in_chans=3, num_classes=1000, 
                 depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], 
                 kernel_sizes=7, drop_path_rate=0., layer_scale_init_value=1e-6,
                 # Micro Design Specifics
                 act_layer=nn.GELU, 
                 norm_layer=LayerNorm,
                 fewer_acts=True,
                 fewer_norms=True,
                 final_norm_after_pool=False):
        super().__init__()
        # Select final normalization on the feature map or on the pooled vector.
        self.final_norm_after_pool = final_norm_after_pool

        self.downsample_layers = nn.ModuleList() 
        
        stem_norm = nn.BatchNorm2d if norm_layer == nn.BatchNorm2d else LayerNorm
        
        stem_norm_layer = stem_norm(dims[0]) if stem_norm == nn.BatchNorm2d else stem_norm(dims[0], data_format="channels_first")
            
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            stem_norm_layer
        )
        self.downsample_layers.append(stem)

        for i in range(3):
            ds_norm_layer = stem_norm(dims[i]) if stem_norm == nn.BatchNorm2d else stem_norm(dims[i], data_format="channels_first")
            downsample_layer = nn.Sequential(
                ds_norm_layer,
                nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList() 
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        cur = 0
        
        if isinstance(kernel_sizes, int): kernel_sizes = [kernel_sizes] * 4
            
        for i in range(4):
            stage = nn.Sequential(
                *[RefactoredConvNeXtBlock(dim=dims[i], 
                                kernel_size=kernel_sizes[i],
                                drop_path=dp_rates[cur + j], 
                                layer_scale_init_value=layer_scale_init_value,
                                # Pass Micro settings
                                act_layer=act_layer,
                                norm_layer=norm_layer,
                                fewer_acts=fewer_acts,
                                fewer_norms=fewer_norms)
                  for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        # Final Norm
        if self.final_norm_after_pool:
            self.norm = nn.BatchNorm1d(dims[-1]) if stem_norm == nn.BatchNorm2d else nn.LayerNorm(dims[-1], eps=1e-6)
        else:
            self.norm = stem_norm(dims[-1]) if stem_norm == nn.BatchNorm2d else stem_norm(dims[-1], data_format="channels_first")
        self.head = nn.Linear(dims[-1], num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        if self.final_norm_after_pool:
            return self.norm(x.mean([-2, -1]))
        x = self.norm(x)
        
        return x.mean([-2, -1])

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x
    
def create_micro_model(model_name, num_classes=1000, drop_path_rate=0.):
    common_args = dict(
        depths=[3, 3, 9, 3], 
        dims=[96, 192, 384, 768], 
        kernel_sizes=7, 
        num_classes=num_classes, 
        drop_path_rate=drop_path_rate
    )
    
    if model_name == 'convnext_phase5_large_kernel':
        print("[Model] Phase 5: Large Kernel (Structurally ConvNeXt, but ReLU+BN+ManyActs)")
        return ConvNeXtRoadmapMicro(**common_args,
                                    act_layer=nn.ReLU,
                                    norm_layer=nn.BatchNorm2d,
                                    fewer_acts=False,
                                    fewer_norms=False)

    # 2. Micro 6.1: Replacing ReLU with GELU
    elif model_name == 'convnext_micro_gelu':
        print("[Model] Micro 6.1: ReLU -> GELU")
        return ConvNeXtRoadmapMicro(**common_args,
                                    act_layer=nn.GELU,
                                    norm_layer=nn.BatchNorm2d,
                                    fewer_acts=False,
                                    fewer_norms=False)

    # 3. Micro 6.2: Fewer Activation Functions
    elif model_name == 'convnext_micro_fewer_acts':
        print("[Model] Micro 6.2: Fewer Activations")
        return ConvNeXtRoadmapMicro(**common_args,
                                    act_layer=nn.GELU,
                                    norm_layer=nn.BatchNorm2d,
                                    fewer_acts=True,  
                                    fewer_norms=False)

    # 4. Micro 6.3: Fewer Normalization Layers
    elif model_name == 'convnext_micro_fewer_norms':
        print("[Model] Micro 6.3: Fewer Norms")
        return ConvNeXtRoadmapMicro(**common_args,
                                    act_layer=nn.GELU,
                                    norm_layer=nn.BatchNorm2d,
                                    fewer_acts=True,
                                    fewer_norms=True) 

    # Replace BatchNorm with LayerNorm before pooling.
    elif model_name == 'convnext_micro_ln' or model_name == 'convnext_tiny':
        print("[Model] Micro 6.4: BN -> LN (Final)")
        return ConvNeXtRoadmapMicro(**common_args,
                                    act_layer=nn.GELU,
                                    norm_layer=LayerNorm,
                                    fewer_acts=True,
                                    fewer_norms=True)

    # Apply the final LayerNorm after pooling.
    elif model_name == 'convnext_micro_ln_postpool':
        print("[Model] Micro 6.4: BN -> LN, final norm after pooling")
        return ConvNeXtRoadmapMicro(**common_args,
                                    act_layer=nn.GELU,
                                    norm_layer=LayerNorm,
                                    fewer_acts=True,
                                    fewer_norms=True,
                                    final_norm_after_pool=True)

    # Official ConvNeXt-T with linear pointwise layers and separate downsampling.
    elif model_name == 'convnext_tiny_official':
        from models.convnext import ConvNeXt
        print("[Model] official ConvNeXt-T")
        return ConvNeXt(depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], num_classes=num_classes,
                        drop_path_rate=drop_path_rate, layer_scale_init_value=1e-6)
    
    else:
        raise ValueError(f"Unknown micro model: {model_name}")
