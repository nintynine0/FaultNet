import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import torch.nn.functional as F
from models.pointnet2_utils import PointNetSetAbstraction,PointNetFeaturePropagation
from scipy.optimize import linear_sum_assignment

class get_model(nn.Module):
    def __init__(self, num_classes):
        super(get_model, self).__init__()
        self.sa1 = PointNetSetAbstraction(1024, 0.1, 32, 3 + 3, [32, 32, 64], False)
        self.sa2 = PointNetSetAbstraction(256, 0.2, 32, 64 + 3, [64, 64, 128], False)
        self.sa3 = PointNetSetAbstraction(64, 0.4, 32, 128 + 3, [128, 128, 256], False)
        self.sa4 = PointNetSetAbstraction(16, 0.8, 32, 256 + 3, [256, 256, 512], False)
        self.fp4 = PointNetFeaturePropagation(768, [256, 256])
        self.fp3 = PointNetFeaturePropagation(384, [256, 256])
        self.fp2 = PointNetFeaturePropagation(320, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])
        self.conv1 = nn.Conv1d(128, 128, 1) 
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.7)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, xyz):
        l0_points = xyz
        l0_xyz = xyz[:,:3,:]

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)

        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))
        x = self.conv2(x)
        x = x.permute(0, 2, 1)
        return x, l4_points

def batch_clustering_similarity_loss(pred, true, eps=1e-8):
    """
    input: pred shape [B, N, D]
           true shape [B, N]
    output: average pairwise similarity loss over batch
    """
    B, N, D = pred.shape
    pred_norm = pred / (pred.norm(dim=-1, keepdim=True) + eps)
    S_pred = pred_norm @ pred_norm.transpose(1, 2)
    S_true = (true.unsqueeze(2) == true.unsqueeze(1)).to(torch.float32).to(pred.device)
    weight = S_true.sum(dim=2).clamp(min=1.0).unsqueeze(1) * S_true.sum(dim=1).clamp(min=1.0).unsqueeze(2)

    pos_margin = 0.7
    neg_margin = 0.3

    diff = F.relu(pos_margin - S_pred) * S_true + F.relu(S_pred - neg_margin) * (1-S_true)
    loss = (diff / weight).sum(dim=(1,2)).mean()
    return loss

class get_loss(nn.Module):
    def __init__(self):
        super(get_loss, self).__init__()

    def forward(self, pred, target): #, trans_feat, weight):
        """
        pred: (batchsize, num_points, num_classes)
        target: (batchsize, num_points)
        """
        sim_loss = batch_clustering_similarity_loss(pred, target)
        return sim_loss

if __name__ == '__main__':
    import  torch
    model = get_model(13)
    xyz = torch.rand(6, 9, 2048)
    (model(xyz))
