"""DSNT式熱圖座標輸出；保留本專案2x/W-1座標慣例。"""
import torch
from torch import nn
from torch.nn import functional as F
from .model import build_model


def coordinate_grid(size=28):
    line=torch.linspace(-1.,1.,size)
    # 不依賴新版meshgrid indexing參數，便於舊JetBot環境。
    xs=line.view(1,1,1,size).expand(1,1,size,size)
    ys=line.view(1,1,size,1).expand(1,1,size,size)
    return xs.contiguous(),ys.contiguous()


def expectation(heatmap,xgrid,ygrid):
    x=(heatmap*xgrid).sum(dim=(2,3))
    y=(heatmap*ygrid).sum(dim=(2,3))
    return torch.cat((x,y),dim=1)


class SpatialRegressor(nn.Module):
    def __init__(self,coord=False,pretrained=False):
        super(SpatialRegressor,self).__init__()
        self.backbone=build_model(coord,pretrained)
        self.backbone.fc=nn.Identity()
        # 224輸入保留14x14末端特徵；權重形狀不變，保留預訓練值。
        self.backbone.layer4[0].conv1.stride=(1,1)
        self.backbone.layer4[0].downsample[0].stride=(1,1)
        self.head=nn.Sequential(nn.Conv2d(512,64,1),nn.ReLU(),nn.Conv2d(64,1,1))
        x,y=coordinate_grid(28)
        self.register_buffer('xgrid',x);self.register_buffer('ygrid',y)

    def heatmaps(self,images):
        b=self.backbone
        features=b.maxpool(b.relu(b.bn1(b.conv1(images))))
        features=b.layer4(b.layer3(b.layer2(b.layer1(features))))
        logits=F.interpolate(self.head(features),size=(28,28),mode='bilinear',align_corners=False)
        return torch.softmax(logits.flatten(2),dim=2).view(-1,1,28,28)

    def forward(self,images):
        return expectation(self.heatmaps(images),self.xgrid,self.ygrid)

    def training_output(self,images):
        heatmap=self.heatmaps(images)
        return expectation(heatmap,self.xgrid,self.ygrid),heatmap


def gaussian_js(heatmap,target,xgrid,ygrid,sigma_bins=1.5):
    sigma=2.0/(heatmap.shape[-1]-1)*sigma_bins
    squared=(xgrid-target[:,0,None,None,None])**2+(ygrid-target[:,1,None,None,None])**2
    gaussian=torch.exp(-squared/(2*sigma*sigma))
    gaussian=gaussian/gaussian.sum(dim=(2,3),keepdim=True).clamp_min(1e-12)
    p=heatmap.clamp_min(1e-8);q=gaussian.clamp_min(1e-8)
    middle=(p+q)/2
    return (.5*(p*(p.log()-middle.log())+q*(q.log()-middle.log())).sum(dim=(1,2,3))).mean()


def make_model(variant,pretrained=False):
    if variant['spatial']:return SpatialRegressor(variant['coord'],pretrained)
    return build_model(variant['coord'],pretrained)
