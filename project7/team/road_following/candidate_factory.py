"""單模型與固定等權融合模型，推論時不需訓練程式。"""
from torch import nn
from .spatial_model import make_model


class EqualFusion(nn.Module):
    def __init__(self,variants):
        super(EqualFusion,self).__init__()
        self.models=nn.ModuleList([make_model(v,False) for v in variants])
        self.channels=[5 if v['coord'] else 3 for v in variants]

    def forward(self,images):
        first=self.models[0](images[:,:self.channels[0]])
        second=self.models[1](images[:,:self.channels[1]])
        return .5*(first+second)


def build_candidate(manifest):
    if 'members' in manifest:return EqualFusion(manifest['members'])
    return make_model(manifest['variant'],False)
