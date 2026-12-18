import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import torch.nn.functional as F
from models.pointnet2_utils import PointNetSetAbstraction,PointNetFeaturePropagation
from scipy.optimize import linear_sum_assignment

def match_clusters(true_labels, pred_labels, num_classes):
    """
    Matches predicted clusters with true clusters using the Hungarian algorithm.
    Handles batched data where shape is (batch_size, num_points).
    
    Args:
        true_labels: Ground truth labels (batch_size, num_points)
        pred_labels: Predicted labels (batch_size, num_points)
        num_classes: Number of clusters
    
    Returns:
        pred_labels_matched: Remapped predicted labels (batch_size, num_points)
    """
    device = true_labels.device
    batch_size, num_points = true_labels.shape
    if isinstance(pred_labels, torch.Tensor):
        pred_labels = pred_labels.cpu().numpy()
    if isinstance(true_labels, torch.Tensor):
        true_labels = true_labels.cpu().numpy()
    true_labels = true_labels.astype(int)
    pred_labels = pred_labels.astype(int)
    pred_labels_matched = np.zeros_like(pred_labels)

    for i in range(batch_size):  # Process each sample in the batch
        # Convert tensors to NumPy for processing
        true_labels_i = true_labels[i]
        pred_labels_i = pred_labels[i]

        # Compute confusion matrix
        conf_matrix = np.zeros((num_classes, num_classes))
        for j in range(num_points):
            if pred_labels_i[j] < num_classes:  # Avoid out-of-bounds errors
                conf_matrix[true_labels_i[j], pred_labels_i[j]] += 1

        # Solve assignment problem
        row_ind, col_ind = linear_sum_assignment(-conf_matrix)  # Maximize alignment

        # Create a mapping
        mapping = {col: row for row, col in zip(row_ind, col_ind)}

        # Apply the mapping
        pred_labels_matched[i] = np.array([mapping.get(label, 0) for label in pred_labels_i])

    return torch.tensor(pred_labels_matched, dtype=torch.long, device=device)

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
        self.drop1 = nn.Dropout(0.5)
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
        x = F.softmax(x, dim=1)
        x = x.permute(0, 2, 1)
        return x, l4_points

def pairwise_similarity_matrix(labels):
    """
    输入: labels shape (B, N)
    输出: pairwise similarity matrix, shape (B, N, N)
    """
    B, N = labels.shape
    labels = labels.unsqueeze(2)  # shape (B, N, 1)
    return (labels == labels.transpose(1, 2)).float()  # shape (B, N, N)

def batch_clustering_similarity_loss(pred, true, mask):
    """
    input: shape (B,N)
    output: average pairwise similarity loss over batch
    """
    S_pred = torch.einsum('bni,bmi->bnm', pred, pred)
    S_true = pairwise_similarity_matrix(true)

    pairwise_mask = mask.unsqueeze(2) & mask.unsqueeze(1)

    diff = ((S_pred - S_true) ** 2) * pairwise_mask
    valid_pairs = pairwise_mask.sum(dim=(1, 2)) + 1e-6
    loss_per_sample = diff.sum(dim=(1, 2)) / valid_pairs
    return loss_per_sample.mean()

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

class get_loss_flexible(nn.Module):
    def __init__(self):
        super(get_loss_flexible, self).__init__()

    def forward(self, pred, target, mask): #, trans_feat, weight):
        """
        pred: (batchsize, num_points, num_classes)
        target: (batchsize, num_points)
        mask: (batchsize, num_points)
        """
        sim_loss = batch_clustering_similarity_loss(pred, target, mask)
        return sim_loss

if __name__ == '__main__':
    import  torch
    model = get_model(13)
    xyz = torch.rand(6, 9, 2048)
    (model(xyz))
