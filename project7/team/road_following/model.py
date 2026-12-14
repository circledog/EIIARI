import numpy as np
from PIL import Image
import torch
from torch import nn
import torchvision.models as models

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

def build_model(coord=False, pretrained=False, spatial_pool=1):
    # 保持 torchvision ResNet18 的 state_dict keys，兼容課堂舊版 torchvision。
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    except (AttributeError, TypeError):
        model = models.resnet18(pretrained=pretrained)
    if coord:
        original = model.conv1
        conv = nn.Conv2d(5,64,kernel_size=7,stride=2,padding=3,bias=False)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:,:3].copy_(original.weight)
        model.conv1=conv
    if spatial_pool not in (1, 2):
        raise ValueError('spatial_pool must be 1 or 2')
    if spatial_pool == 2:
        # 固定 224 輸入產生 7x7 特徵；四個重疊區域保留粗略位置資訊。
        # 使用標準 AvgPool 便於舊版 torch2trt 轉換。
        model.avgpool=nn.AvgPool2d(kernel_size=4,stride=3)
    model.fc=nn.Linear(512*spatial_pool*spatial_pool,2)
    return model

def rgb_to_array(image, coord=False):
    image=image.convert('RGB').resize((224,224),Image.BILINEAR)
    a=np.asarray(image,dtype=np.float32).transpose(2,0,1)/255.0
    a=(a-MEAN)/STD
    if coord:
        # 額外座標通道在前處理生成，部署模型仍只有標準卷積算子。
        ys,xs=np.meshgrid(np.linspace(-1,1,224,dtype=np.float32),
                          np.linspace(-1,1,224,dtype=np.float32),indexing='ij')
        a=np.concatenate((a,xs[None],ys[None]),axis=0)
    return np.ascontiguousarray(a,dtype=np.float32)

def preprocess_bgr(frame,coord=False,device='cpu',half=False):
    # 課堂配方：保持BGR順序。
    image=Image.fromarray(np.asarray(frame).copy())
    tensor=torch.from_numpy(rgb_to_array(image,coord)).unsqueeze(0).to(device)
    return tensor.half() if half else tensor.float()

def pixel_to_normalized(x,y,w,h):
    return np.array([2*x/w-1,2*y/h-1],dtype=np.float32)

def mirror_target(target,width=224):
    # x'=width-1-x；與直接 -x_norm 相差一個像素，必須一致處理。
    return np.array([-target[0]-2.0/width,target[1]],dtype=np.float32)
