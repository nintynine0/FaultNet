"""
Add another layer from the second to last layer to output a 2-number possibility [p(be a fault eq), p(be a noise eq)], Loss = loss(whether_noise) + loss(which class)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import torch.nn.functional as F
from models.pointnet2_utils import PointNetSetAbstraction,PointNetFeaturePropagation
from scipy.optimize import linear_sum_assignment


class get_model(nn.Module):
    def __init__(self):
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
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, 2, 1)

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
        #x = F.softmax(x, dim=1)
        x = x.permute(0, 2, 1)
        return x

def batch_noise_loss(pred_noise, true):
    """
    #true = torch.tensor([[[0,1] if i!=-1 else [1,0] for i in a] for a in true])
    true = (true != -1).long()
    true_onehot = F.one_hot(true, num_classes=2).float()
    true = true_onehot.cuda() #[1,0]:noise
    
    epsilon = 1e-12
    pred_noise = torch.clamp(pred_noise, min=epsilon, max=1-epsilon)
    diff = -torch.sum(true * torch.log(pred_noise), dim=-1)
    #diff = (pred_noise - true) ** 2
    loss_per_sample = diff.mean()
    return loss_per_sample
    """
    true = (true != -1).long().to(pred_noise.device)
    loss = F.cross_entropy(pred_noise.reshape(-1,2), true.reshape(-1))
    return loss

class get_loss(nn.Module):
    def __init__(self):
        super(get_loss, self).__init__()

    def forward(self, pred_noise, target): #, trans_feat, weight):
        """
        pred_fault: (batchsize, num_points, num_classes)
        pred_noise: (batchsize, num_points, 2)
        target: (batchsize, num_points)
        """
        noise_loss = batch_noise_loss(pred_noise, target)
        return noise_loss

if __name__ == '__main__':
    import  torch
    model = get_model(13)
    xyz = torch.rand(6, 9, 2048)
    (model(xyz))
