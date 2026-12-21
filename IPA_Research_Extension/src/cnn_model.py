"""Phase 4 custom depthwise-separable CNN; no pretrained weights or external data."""
from __future__ import annotations
import os
import random
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


class SeparableBlock(nn.Sequential):
    def __init__(self, incoming, outgoing, stride):
        super().__init__(
            nn.Conv2d(incoming,incoming,3,stride=stride,padding=1,groups=incoming,bias=False),
            nn.BatchNorm2d(incoming),nn.ReLU6(inplace=False),
            nn.Conv2d(incoming,outgoing,1,bias=False),nn.BatchNorm2d(outgoing),nn.ReLU6(inplace=False))


class CompactPAD(nn.Module):
    """15,114-parameter custom model. Not an official MiniFASNet implementation."""
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,16,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(16),nn.ReLU6(),
            SeparableBlock(16,24,2),SeparableBlock(24,32,2),SeparableBlock(32,48,2),
            SeparableBlock(48,64,1),SeparableBlock(64,96,2),nn.AdaptiveAvgPool2d(1))
        self.head=nn.Linear(96,2)

    def forward(self, image):
        return self.head(self.features(image).flatten(1))


def configure(seed=42):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    # set_num_interop_threads can only be set before parallel work in a process.
    try: torch.set_num_interop_threads(2)
    except RuntimeError: pass
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def rgb_image(image):
    height,width=image.shape[:2]
    interpolation=cv2.INTER_AREA if height>128 or width>128 else cv2.INTER_LINEAR
    return cv2.cvtColor(cv2.resize(image,(128,128),interpolation=interpolation),cv2.COLOR_BGR2RGB)


def rgb_tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).to(torch.float32).div_(255.)


class CachedRGB(Dataset):
    """Lazy read-only memmap; one image is copied per access, no augmentation."""
    def __init__(self,path,labels,indices):
        self.path=str(path);self.labels=np.asarray(labels,dtype=np.int64)
        self.indices=np.asarray(indices,dtype=int);self._images=None

    def __len__(self): return len(self.indices)

    def __getitem__(self,item):
        if self._images is None: self._images=np.load(self.path,mmap_mode="r",allow_pickle=False)
        index=int(self.indices[item])
        return rgb_tensor(np.array(self._images[index],copy=True)),int(self.labels[index])


def architecture_spec():
    model=CompactPAD().eval();rows=[];hooks=[]
    def hook(name):
        def record(layer,inputs,output):
            macs=0
            if isinstance(layer,nn.Conv2d):
                macs=output.shape[2]*output.shape[3]*layer.out_channels*(layer.in_channels//layer.groups)*np.prod(layer.kernel_size)
            elif isinstance(layer,nn.Linear): macs=layer.in_features*layer.out_features
            rows.append(dict(layer=name,type=type(layer).__name__,input_shape=list(inputs[0].shape),
                output_shape=list(output.shape),trainable_parameters=sum(p.numel() for p in layer.parameters(recurse=False)),
                multiply_accumulates=int(macs)))
        return record
    for name,layer in model.named_modules():
        if name and not list(layer.children()):hooks.append(layer.register_forward_hook(hook(name)))
    with torch.inference_mode():model(torch.zeros(1,3,128,128))
    for handle in hooks:handle.remove()
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    macs=sum(r['multiply_accumulates'] for r in rows)
    return dict(name="IPA CompactPAD custom depthwise-separable CNN",official_minifasnet=False,
        pretrained=False,input="RGB float32 NCHW /255, 128x128; no fitted normalization or augmentation",
        output="Two logits: live=0, replay=1",trainable_parameters=count,multiply_accumulates=macs,
        approximate_flops=2*macs,complexity_scope="Conv/linear MACs only; 2 FLOPs/MAC; excludes BN, activation, pooling and preprocessing",
        layers=rows,inspiration="https://arxiv.org/abs/1704.04861")
