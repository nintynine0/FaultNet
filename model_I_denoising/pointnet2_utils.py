import torch
import torch.nn as nn
import torch.nn.functional as F
from time import time
import numpy as np
import matplotlib.pyplot as plt

def timeit(tag, t):
    print("{}: {}s".format(tag, time() - t))
    return time()

def pc_normalize(pc):
    l = pc.shape[0]
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc

def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.

    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def index_points(points, idx):
    """

    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    N = points.shape[1]
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    B, N, C = points.shape
    if torch.any(idx >= N) or torch.any(idx < 0):
        print("Index out of range! Max N is", N)
        print("idx max:", idx.max().item(), "idx min:", idx.min().item())
        assert False
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def farthest_point_sample_density(
    xyz: torch.Tensor,
    npoint: int,
    voxel_size: float = 0.1,
    gamma: float = 5.0
):
    """
    Density-aware FPS (D-FPS) with voxel-based density.
    Args:
        xyz: [B, N, 3] float tensor
        npoint: number of samples
        voxel_size: 体素边长（同坐标单位），越小越“敏感”
        gamma: 密度惩罚强度。>0 时稠密区域被抑制，建议 0.5~2
        lam: 几何距离与密度加权的混合系数，1=只用密度加权距离，0=标准FPS
    Returns:
        centroids: [B, npoint] long
        density:   [B, N] 每点体素计数（可用于调参/可视化）
    """
    device = xyz.device
    B, N, C = xyz.shape
    assert C == 3

    # --- 1) 体素化估计局部密度（O(N)且易并行） ---
    # 为避免跨 batch 混淆，把 batch_id 也纳入哈希键
    xyz_min = xyz.amin(dim=1, keepdim=True)  # [B,1,3]
    coords = torch.div(xyz - xyz_min, voxel_size, rounding_mode="trunc").to(torch.int32)  # [B,N,3]
    batch_ids = torch.arange(B, device=device, dtype=torch.int32)[:, None].expand(B, N)   # [B,N]
    keys = torch.stack([batch_ids, coords[..., 0], coords[..., 1], coords[..., 2]], dim=-1)  # [B,N,4]
    keys = keys.view(-1, 4)

    uniq, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True, dim=0)
    voxel_counts = counts[inverse].view(B, N).to(xyz.dtype)  # 每点所在体素的点数 = 密度代理
    voxel_counts[voxel_counts>=torch.quantile(voxel_counts.float(), 0.5)] = torch.quantile(voxel_counts.float(), 0.5)
    #voxel_counts[voxel_counts>=10] = 10
    # 归一化（避免量纲影响），并构造密度权重：稀疏(小密度) -> 权重大；稠密 -> 权重小
    #dens_norm = voxel_counts / (voxel_counts.mean(dim=1, keepdim=True) + 1e-8)  # [B,N]
    # 权重 w：对“最远距离”进行缩放；密度越大，w越小（抑制）
    w = (voxel_counts.clamp(min=1)).pow(gamma)  # 稀疏(密度小)->w大；稠密->w小

    # --- 2) 标准 FPS 主循环，但把“当前最远距离”替换为加权距离 ---
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    # 维护两套距离：raw 距离（几何），eff 有效距离（加权）
    dist_raw = torch.full((B, N), 1e10, dtype=xyz.dtype, device=device)
    dist_eff = torch.full((B, N), 1e10, dtype=xyz.dtype, device=device)

    # 随机起点（也可选密度最小的点作为起点：farthest = voxel_counts.argmin(dim=1)）
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_idx = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_idx, farthest, :].view(B, 1, 3)       # [B,1,3]
        # 几何距离增量更新
        d2 = ((xyz - centroid) ** 2).sum(-1)                       # [B,N]
        mask = d2 < dist_raw
        dist_raw[mask] = d2[mask]

        # 构造有效距离：blend(几何, 加权几何)
        #   eff = (1-lam) * dist_raw + lam * (dist_raw * w)
        score = dist_raw * w#(1.0 - lam) * dist_raw + lam * (dist_raw * w)

        # 选择下一个“最远”的点（按有效距离）
        farthest = score.argmax(dim=-1)

    return centroids#, voxel_counts



def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    
    # Pick random nsample points within radius
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz) # [B, S, N]
    mask = sqrdists > radius ** 2
    group_idx[mask] = N
    
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    dists = torch.sqrt(square_distance(new_xyz, xyz) + 1e-10) # [B, S, N]

    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    # sample by bins to know every scale
    bins = [0, 0.2*radius, 0.5*radius, radius]
    counts = [int(nsample*0.5), int(nsample*0.3), int(nsample*0.2)]
    
    group_idx_out = torch.full((B, S, nsample), 0, device=xyz.device, dtype=torch.long)
   
    for i in range(len(counts)):
        lower = bins[i]
        upper = bins[i+1]
    
        weight = ((dists >= lower) & (dists < upper)).float()       # [B, S, N]
        prob_2d = (weight / (weight.sum(dim=-1, keepdim=True) + 1e-6)).view(-1, N)       # [B*S, N]
        valid = (prob_2d.sum(dim=-1) > 0)                           # [B*S]
        del weight
    
        chosen = torch.zeros(prob_2d.size(0), counts[i], dtype=torch.long, device=device)
        if valid.any():
            chosen_valid = torch.multinomial(prob_2d[valid], counts[i], replacement=True)  # [#valid, count]
            chosen[valid] = chosen_valid
    
        chosen = chosen.view(B, S, counts[i])                       # [B, S, count]
        selected = group_idx.gather(2, chosen)                      # [B, S, count]
    
        group_idx_out[:, :, sum(counts[:i]):sum(counts[:i+1])] = selected
    
    return group_idx_out
    """
    return group_idx

def query_ball_point_v2(radius, nsample, xyz, new_xyz):
    """
    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    
    # Pick random nsample points within radius
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    dists = torch.sqrt(square_distance(new_xyz, xyz) + 1e-10) # [B, S, N]

    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    # sample by bins to know every scale
    bins = [0, 0.2*radius, 0.5*radius, radius]
    counts = [int(nsample*0.5), int(nsample*0.3), int(nsample*0.2)]
    
    group_idx_out = torch.full((B, S, nsample), 0, device=xyz.device, dtype=torch.long)
   
    for i in range(len(counts)):
        lower = bins[i]
        upper = bins[i+1]
    
        weight = ((dists >= lower) & (dists < upper)).float()       # [B, S, N]
        prob_2d = (weight / (weight.sum(dim=-1, keepdim=True) + 1e-6)).view(-1, N)       # [B*S, N]
        valid = (prob_2d.sum(dim=-1) > 0)                           # [B*S]
        del weight
    
        chosen = torch.zeros(prob_2d.size(0), counts[i], dtype=torch.long, device=device)
        if valid.any():
            chosen_valid = torch.multinomial(prob_2d[valid], counts[i], replacement=True)  # [#valid, count]
            chosen[valid] = chosen_valid
    
        chosen = chosen.view(B, S, counts[i])                       # [B, S, count]
        selected = group_idx.gather(2, chosen)                      # [B, S, count]
    
        group_idx_out[:, :, sum(counts[:i]):sum(counts[:i+1])] = selected
    
    return group_idx_out


def sample_and_group(npoint, radius, nsample, xyz, points, returnfps=True):
    """
    Input:
        npoint:
        radius:
        nsample:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, npoint, nsample, 3]
        new_points: sampled points data, [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    S = npoint
    #fps_idx = farthest_point_sample(xyz, npoint) # [B, npoint]
    fps_idx = farthest_point_sample_density(xyz, npoint, gamma=1) # [B, npoint]
    
    new_xyz = index_points(xyz, fps_idx)
    idx = query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, idx) # [B, npoint, nsample, C]
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)

    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1) # [B, npoint, nsample, C+D]
    else:
        new_points = grouped_xyz_norm
    if returnfps:
        return new_xyz, new_points, grouped_xyz, fps_idx
    else:
        return new_xyz, new_points

def sample_and_group_v2(npoint, radius, nsample, xyz, points, returnfps=False):
    """
    Input:
        npoint:
        radius:
        nsample:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, npoint, nsample, 3]
        new_points: sampled points data, [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    S = npoint
    fps_idx = farthest_point_sample(xyz, npoint) # [B, npoint]
    new_xyz = index_points(xyz, fps_idx)
    idx = query_ball_point_v2(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, idx) # [B, npoint, nsample, C]
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)

    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1) # [B, npoint, nsample, C+D]
    else:
        new_points = grouped_xyz_norm
    if returnfps:
        return new_xyz, new_points, grouped_xyz, fps_idx
    else:
        return new_xyz, new_points



def sample_and_group_all(xyz, points):
    """
    Input:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, 1, 3]
        new_points: sampled points data, [B, 1, N, 3+D]
    """
    device = xyz.device
    B, N, C = xyz.shape
    new_xyz = torch.zeros(B, 1, C).to(device)
    grouped_xyz = xyz.view(B, 1, N, C)
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points


class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points, grouped_xyz, fps_idx = sample_and_group(self.npoint, self.radius, self.nsample, xyz, points)
        """
        for i in range(grouped_xyz.size()[1]):
            master = new_xyz[0][i].cpu().numpy()
            neighbor = grouped_xyz[0][i].cpu().numpy()
            plt.figure(figsize=(6,6))
            plt.scatter(xyz.cpu().numpy()[0,:,0], xyz.cpu().numpy()[0,:,1], s=1, c='grey')
            plt.scatter(neighbor[:,0], neighbor[:,1], s=1, c='b')
            plt.scatter(master[0], master[1], s=10, c='r')
            plt.axis('equal')
            plt.savefig('plot/abstraction_'+str(i)+'.png')
            plt.close()
        """
        # new_xyz: sampled points position data, [B, npoint, C]
        # new_points: sampled points data, [B, npoint, nsample, C+D] - C: relative coordinates of 32 neighbors, D: features of 32 neighbors
        # grouped_xyz: neighboring, [B, npoint, nsample, C]
        # fps_idx: samples_points index, [B, npoint]
        new_points = new_points.permute(0, 3, 2, 1) # [B, C+D, nsample,npoint]
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
        # new_points: [B, out_channel, nsample, npoint]

        new_points, max_idx = torch.max(new_points, 2)#[0]
        new_xyz = new_xyz.permute(0, 2, 1)
        return new_xyz, new_points


class PointNetSetAbstraction_v2(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all):
        super(PointNetSetAbstraction_v2, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points = sample_and_group_v2(self.npoint, self.radius, self.nsample, xyz, points)
        # new_xyz: sampled points position data, [B, npoint, C]
        # new_points: sampled points data, [B, npoint, nsample, C+D]
        new_points = new_points.permute(0, 3, 2, 1) # [B, C+D, nsample,npoint]
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points =  F.relu(bn(conv(new_points)))

        new_points = torch.max(new_points, 2)[0]
        new_xyz = new_xyz.permute(0, 2, 1)
        return new_xyz, new_points



class PointNetSetAbstractionMsg(nn.Module):
    def __init__(self, npoint, radius_list, nsample_list, in_channel, mlp_list):
        super(PointNetSetAbstractionMsg, self).__init__()
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        for i in range(len(mlp_list)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3
            for out_channel in mlp_list[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        B, N, C = xyz.shape
        S = self.npoint
        new_xyz = index_points(xyz, farthest_point_sample(xyz, S))
        new_points_list = []
        for i, radius in enumerate(self.radius_list):
            K = self.nsample_list[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz -= new_xyz.view(B, S, 1, C)
            if points is not None:
                grouped_points = index_points(points, group_idx)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz

            grouped_points = grouped_points.permute(0, 3, 2, 1)  # [B, D, K, S]
            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points =  F.relu(bn(conv(grouped_points)))
            new_points = torch.max(grouped_points, 2)[0]  # [B, D', S]
            new_points_list.append(new_points)

        new_xyz = new_xyz.permute(0, 2, 1)
        new_points_concat = torch.cat(new_points_list, dim=1)
        return new_xyz, new_points_concat


class PointNetFeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super(PointNetFeaturePropagation, self).__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        """
        Input:
            xyz1: input points position data, [B, C, N]
            xyz2: sampled input points position data, [B, C, S]
            points1: input points data, [B, D, N]
            points2: input points data, [B, D, S]
        Return:
            new_points: upsampled points data, [B, D', N]
        """
        xyz1 = xyz1.permute(0, 2, 1)
        xyz2 = xyz2.permute(0, 2, 1)

        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # [B, N, 3]

            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            interpolated_points = torch.sum(index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2)

        if points1 is not None:
            points1 = points1.permute(0, 2, 1)
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        new_points = new_points.permute(0, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
        return new_points

