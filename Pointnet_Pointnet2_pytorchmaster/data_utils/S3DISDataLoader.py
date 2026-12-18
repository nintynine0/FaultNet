import os
import numpy as np
import glob

from tqdm import tqdm
from torch.utils.data import Dataset

class S3DISDataset_flexible(Dataset):
    def __init__(self, split='train', data_root='../synthetic/samples/', num_point=4096, transform=None):
        super().__init__()
        self.num_point = num_point
        self.transform = transform
        file_names = glob.glob(data_root+'*.npy')
        file_names.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
        
        file_names = file_names[:50000]

        self.sample_points, self.sample_labels = [], []
        #self.sample_coord_min, self.sample_coord_max = [], []
        self.scale = []
        num_point_all = []
        labelweights = np.zeros(10)

        if split == 'train':
            file_names = file_names[:int(0.8*len(file_names))]
        else:
            file_names = file_names[int(0.8*len(file_names)):]

        for file_path in tqdm(file_names, total=len(file_names)):
            file_data = np.load(file_path, allow_pickle=True)  # xyz,label, N*4

            points, labels = file_data[:,:3], file_data[:,3]

            # !!!!!!!!!!
            points = points[labels != -1]
            labels = labels[labels != -1]

            # augmentation: switch labels: 1,2,3 -> 2,3,1
            #...

            #tmp, _ = np.histogram(labels, range(10))
            #labelweights += tmp
            labelweights[:] = 1

            coord_min, coord_max = np.amin(points, axis=0)[:3], np.amax(points, axis=0)[:3]
            scale_x, scale_y, scale_z = coord_max - coord_min
            self.scale.append(max(scale_x, scale_y, scale_z))

            self.sample_points.append(points), self.sample_labels.append(labels)
            #self.sample_coord_min.append(coord_min), self.sample_coord_max.append(coord_max)
            num_point_all.append(labels.size)
        labelweights = labelweights.astype(np.float32)
        labelweights = labelweights / np.sum(labelweights)
        self.labelweights = np.power(np.amax(labelweights) / labelweights, 1 / 3.0)
        #print(self.labelweights)
        #sample_prob = num_point_all / np.sum(num_point_all)
        #num_iter = int(np.sum(num_point_all) * sample_rate / num_point)
        room_idxs = [index for index in range(len(file_names))]
        #room_idxs = []
        #for index in range(len(rooms_split)):
        #    room_idxs.extend([index] * int(round(sample_prob[index] * num_iter)))
        self.room_idxs = np.array(room_idxs)
        print("Totally {} samples in data set.".format(len(self.room_idxs)))

    def __getitem__(self, idx):
        room_idx = self.room_idxs[idx]
        points = self.sample_points[room_idx]   # N * 3
        labels = self.sample_labels[room_idx]   # N
        N_points = points.shape[0]

        selected_points = points

        # normalize
        current_points = np.zeros((len(selected_points), 6))  # num_point * 6, normalied_x, normalized_y, normalized_z, dx, dy, dz
        center = np.mean(points, axis=0)
        current_points[:, 0] = (selected_points[:, 0]-center[0]) / self.scale[idx] #(self.sample_coord_max[idx]-self.sample_coord_min[idx])
        current_points[:, 1] = (selected_points[:, 1]-center[1]) / self.scale[idx] #(self.sample_coord_max[idx]-self.sample_coord_min[idx])
        current_points[:, 2] = (selected_points[:, 2]-center[2]) / self.scale[idx] #(self.sample_coord_max[idx]-self.sample_coord_min[idx])
        current_points[:, 3] = selected_points[:, 0]-center[0]
        current_points[:, 4] = selected_points[:, 1]-center[1]
        current_points[:, 5] = selected_points[:, 2]-center[2]
        current_labels = labels
        if self.transform is not None:
            current_points, current_labels = self.transform(current_points, current_labels)
        return current_points, current_labels

    def __len__(self):
        return len(self.sample_labels)#len(self.room_idxs)

class S3DISDataset(Dataset):
    def __init__(self, split='train', data_root='../synthetic/samples/', num_point=4096, transform=None):
        super().__init__()
        self.num_point = num_point
        self.transform = transform
        file_names = glob.glob(data_root+'*.npy')
        file_names.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
        
        file_names = file_names[:50000]

        self.sample_points, self.sample_labels = [], []
        #self.sample_coord_min, self.sample_coord_max = [], []
        self.scale = []
        num_point_all = []
        labelweights = np.zeros(10)

        if split == 'train':
            file_names = file_names[:int(0.8*len(file_names))]
        else:
            file_names = file_names[int(0.8*len(file_names)):]

        for file_path in tqdm(file_names, total=len(file_names)):
            file_data = np.load(file_path, allow_pickle=True)  # xyz,label, N*4

            points, labels = file_data[:,:3], file_data[:,3]

            # !!!!!!!!!!
            points = points[labels != -1]
            labels = labels[labels != -1]

            # augmentation: switch labels: 1,2,3 -> 2,3,1
            #...

            #tmp, _ = np.histogram(labels, range(10))
            #labelweights += tmp
            labelweights[:] = 1

            coord_min, coord_max = np.amin(points, axis=0)[:3], np.amax(points, axis=0)[:3]
            scale_x, scale_y, scale_z = coord_max - coord_min
            self.scale.append(max(scale_x, scale_y, scale_z))

            self.sample_points.append(points), self.sample_labels.append(labels)
            #self.sample_coord_min.append(coord_min), self.sample_coord_max.append(coord_max)
            num_point_all.append(labels.size)
        labelweights = labelweights.astype(np.float32)
        labelweights = labelweights / np.sum(labelweights)
        self.labelweights = np.power(np.amax(labelweights) / labelweights, 1 / 3.0)
        #print(self.labelweights)
        #sample_prob = num_point_all / np.sum(num_point_all)
        #num_iter = int(np.sum(num_point_all) * sample_rate / num_point)
        room_idxs = [index for index in range(len(file_names))]
        #room_idxs = []
        #for index in range(len(rooms_split)):
        #    room_idxs.extend([index] * int(round(sample_prob[index] * num_iter)))
        self.room_idxs = np.array(room_idxs)
        print("Totally {} samples in data set.".format(len(self.room_idxs)))

    def __getitem__(self, idx):
        room_idx = self.room_idxs[idx]
        points = self.sample_points[room_idx]   # N * 3
        labels = self.sample_labels[room_idx]   # N
        N_points = points.shape[0]

        if N_points >= self.num_point:
            selected_point_idxs = np.random.choice(np.arange(N_points), self.num_point, replace=False)
        else:
            selected_point_idxs = np.random.choice(np.arange(N_points), self.num_point, replace=True)
        selected_points = points[selected_point_idxs, :]

        # normalize
        current_points = np.zeros((self.num_point, 6))  # num_point * 6, normalied_x, normalized_y, normalized_z, dx, dy, dz
        center = np.mean(points, axis=0)
        current_points[:, 0] = (selected_points[:, 0]-center[0]) / self.scale[idx] #(self.sample_coord_max[idx]-self.sample_coord_min[idx])
        current_points[:, 1] = (selected_points[:, 1]-center[1]) / self.scale[idx] #(self.sample_coord_max[idx]-self.sample_coord_min[idx])
        current_points[:, 2] = (selected_points[:, 2]-center[2]) / self.scale[idx] #(self.sample_coord_max[idx]-self.sample_coord_min[idx])
        current_points[:, 3] = selected_points[:, 0]-center[0]
        current_points[:, 4] = selected_points[:, 1]-center[1]
        current_points[:, 5] = selected_points[:, 2]-center[2]
        current_labels = labels[selected_point_idxs]
        if self.transform is not None:
            current_points, current_labels = self.transform(current_points, current_labels)
        return current_points, current_labels

    def __len__(self):
        return len(self.sample_labels)#len(self.room_idxs)
    
class ScannetDatasetWholeScene():
    # prepare to give prediction on each points
    def __init__(self, root, block_points=2048, split='test', stride=5, block_size=20, padding=0.01, model_name='pointnet_sem_seg'):
        # if the model is pointnet_sem_seg, then the points is (..., 3), if the model is pointnet2_sem_seg, then the points is (..., 6)
        self.block_points = block_points
        self.block_size = block_size
        self.padding = padding
        self.stride = stride
        self.root = root
        self.split = split
        self.scene_points_num = []
        assert split in ['train', 'test']
        if self.split == 'train':
            self.file_list = [d for d in glob.glob(root+'*.npy')]
            self.file_list.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
            self.file_list = self.file_list[:int(0.8*50000)]
        else:
            self.file_list = [d for d in glob.glob(root+'*.npy')]
            self.file_list.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
            self.file_list = self.file_list[50000:60000]
        self.scene_points_list = []
        self.semantic_labels_list = []
        #self.scale = []
        for file in self.file_list:
            data = np.load(file)
            points, labels = data[:,:3], data[:,3]
            #if model_name == 'pointnet_sem_seg':
            #    self.scene_points_list.append(data[:, :3])
            #elif model_name == 'pointnet2_sem_seg':
            #self.scene_points_list.append(np.tile(data[:,:3], 2))

            points = points[labels != -1]
            labels = labels[labels != -1]

            self.scene_points_list.append(points)
            self.semantic_labels_list.append(labels)
            #coord_min, coord_max = np.amin(points, axis=0)[:3], np.amax(points, axis=0)[:3]
            #scale_x, scale_y, scale_z = coord_max - coord_min
            #self.scale.append(max(scale_x, scale_y, scale_z))
        assert len(self.scene_points_list) == len(self.semantic_labels_list)

        labelweights = np.zeros(10)
        labelweights[:] = 1
        labelweights = labelweights.astype(np.float32)
        labelweights = labelweights / np.sum(labelweights)
        self.labelweights = np.power(np.amax(labelweights) / labelweights, 1 / 3.0)

    def __getitem__(self, index):
        point_set_ini = self.scene_points_list[index]
        points = point_set_ini[:,:3]
        labels = self.semantic_labels_list[index]
        coord_min, coord_max = np.amin(points, axis=0)[:3], np.amax(points, axis=0)[:3]
        grid_x = int(max(np.ceil(float(coord_max[0] - coord_min[0] - self.block_size) / self.stride), 0) + 1)
        grid_y = int(max(np.ceil(float(coord_max[1] - coord_min[1] - self.block_size) / self.stride), 0) + 1)
        data_room, label_room, sample_weight, index_room = np.array([]), np.array([]), np.array([]),  np.array([])
        for index_y in range(0, grid_y):
            for index_x in range(0, grid_x):
                s_x = coord_min[0] + index_x * self.stride
                e_x = min(s_x + self.block_size, coord_max[0])
                s_x = e_x - self.block_size
                s_y = coord_min[1] + index_y * self.stride
                e_y = min(s_y + self.block_size, coord_max[1])
                s_y = e_y - self.block_size
                point_idxs = np.where(
                    (points[:, 0] >= s_x - self.padding) & (points[:, 0] <= e_x + self.padding) & (points[:, 1] >= s_y - self.padding) & (
                                points[:, 1] <= e_y + self.padding))[0]
                if point_idxs.size < 50:
                    continue
                num_batch = int(np.ceil(point_idxs.size / self.block_points))
                point_size = int(num_batch * self.block_points)
                replace = False if (point_size - point_idxs.size <= point_idxs.size) else True
                point_idxs_repeat = np.random.choice(point_idxs, point_size - point_idxs.size, replace=replace)
                point_idxs = np.concatenate((point_idxs, point_idxs_repeat))
                np.random.shuffle(point_idxs)
                data_batch = points[point_idxs, :]
                center = np.mean(data_batch, axis=0)
                normlized_xyz = np.zeros((point_size, 3))
                x_scale = max(data_batch[:,0])-min(data_batch[:,0])
                y_scale = max(data_batch[:,1])-min(data_batch[:,1])
                z_scale = max(data_batch[:,2])-min(data_batch[:,2])
                normlized_xyz[:, 0] = (data_batch[:, 0] - center[0]) / max(x_scale, y_scale, z_scale) #self.room_coord_max[index]
                normlized_xyz[:, 1] = (data_batch[:, 1] - center[1]) / max(x_scale, y_scale, z_scale) #self.room_coord_max[index]
                normlized_xyz[:, 2] = (data_batch[:, 2] - center[2]) / max(x_scale, y_scale, z_scale) #self.room_coord_max[index]
                #data_batch[:, 0] = data_batch[:, 0] - center[0]
                #data_batch[:, 1] = data_batch[:, 1] - center[1]
                #data_batch[:, 2] = data_batch[:, 2] - center[2]
                #data_batch = np.concatenate((normlized_xyz, data_batch), axis=1)
                data_batch = normlized_xyz
                label_batch = labels[point_idxs].astype(int)
                batch_weight = self.labelweights[label_batch]

                data_room = np.vstack([data_room, data_batch]) if data_room.size else data_batch
                label_room = np.hstack([label_room, label_batch]) if label_room.size else label_batch
                sample_weight = np.hstack([sample_weight, batch_weight]) if label_room.size else batch_weight
                index_room = np.hstack([index_room, point_idxs]) if index_room.size else point_idxs
        data_room = data_room.reshape((-1, self.block_points, data_room.shape[1]))
        label_room = label_room.reshape((-1, self.block_points))
        sample_weight = sample_weight.reshape((-1, self.block_points))
        index_room = index_room.reshape((-1, self.block_points))
        return data_room, label_room, sample_weight, index_room

    def __len__(self):
        return len(self.scene_points_list)



class READ_RC():
    # prepare to give prediction on each points
    def __init__(self, file_list, block_points=2048, stride=5, block_size=20, padding=0.01, model_name='pointnet_sem_seg'):
        # if the model is pointnet_sem_seg, then the points is (..., 3), if the model is pointnet2_sem_seg, then the points is (..., 6)
        self.block_points = block_points
        self.block_size = block_size
        self.padding = padding
        self.stride = stride
        self.file_list = file_list
        self.scene_points_num = []
        self.scene_points_list = []
        self.semantic_labels_list = []
        self.room_coord_min, self.room_coord_max = [], []

        for file in self.file_list:
            data = np.load(file)
            points = data[:, :3]
            if model_name == 'pointnet_sem_seg':
                self.scene_points_list.append(data[:, :3])
            #elif model_name == 'pointnet2_sem_seg':
            self.scene_points_list.append(np.tile(data[:,:3], 2))
            #self.semantic_labels_list.append(np.array([l if l<10 else 0 for l in data[:, 3]])) #!!!!!
            mapping = {v: i for i, v in enumerate(dict.fromkeys(data[:,3]))}
            new_nums = [mapping[n] for n in data[:,3]]
            self.semantic_labels_list.append(np.array(new_nums)) #!!!!!

            #coord_min, coord_max = np.amin(points, axis=0)[:3], np.amax(points, axis=0)[:3]
            coord_min, coord_max = np.amin(points-np.mean(points, axis=0)), np.amax(points-np.mean(points, axis=0))
            self.room_coord_min.append(coord_min), self.room_coord_max.append(coord_max)
        assert len(self.scene_points_list) == len(self.semantic_labels_list)

        labelweights = np.zeros(20)
        labelweights[:] = 1
        labelweights = labelweights.astype(np.float32)
        labelweights = labelweights / np.sum(labelweights)
        self.labelweights = np.power(np.amax(labelweights) / labelweights, 1 / 3.0)

    def __getitem__(self, index):
        point_set_ini = self.scene_points_list[index]
        points = point_set_ini[:,:3]
        labels = self.semantic_labels_list[index]
        coord_min, coord_max = np.amin(points, axis=0)[:3], np.amax(points, axis=0)[:3]
        grid_x = max(1, int(np.ceil(float(coord_max[0] - coord_min[0] - self.block_size) / self.stride) + 1))
        grid_y = max(1, int(np.ceil(float(coord_max[1] - coord_min[1] - self.block_size) / self.stride) + 1))
        data_room, label_room, sample_weight, index_room = np.array([]), np.array([]), np.array([]),  np.array([])
        for index_y in range(0, grid_y):
            for index_x in range(0, grid_x):
                s_x = coord_min[0] + index_x * self.stride
                e_x = min(s_x + self.block_size, coord_max[0])
                s_x = e_x - self.block_size
                s_y = coord_min[1] + index_y * self.stride
                e_y = min(s_y + self.block_size, coord_max[1])
                s_y = e_y - self.block_size
                point_idxs = np.where(
                    (points[:, 0] >= s_x - self.padding) & (points[:, 0] <= e_x + self.padding) & (points[:, 1] >= s_y - self.padding) & (
                                points[:, 1] <= e_y + self.padding))[0]
                if point_idxs.size < 50:
                    continue
                num_batch = int(np.ceil(point_idxs.size / self.block_points))
                point_size = int(num_batch * self.block_points)
                replace = False if (point_size - point_idxs.size <= point_idxs.size) else True
                point_idxs_repeat = np.random.choice(point_idxs, point_size - point_idxs.size, replace=replace)
                point_idxs = np.concatenate((point_idxs, point_idxs_repeat))
                np.random.shuffle(point_idxs)
                data_batch = points[point_idxs, :]
                center = np.mean(data_batch, axis=0)
                normlized_xyz = np.zeros((point_size, 3))
                x_scale = max(data_batch[:,0])-min(data_batch[:,0])
                y_scale = max(data_batch[:,1])-min(data_batch[:,1])
                z_scale = max(data_batch[:,2])-min(data_batch[:,2])
                normlized_xyz[:, 0] = (data_batch[:, 0] - center[0]) / max(x_scale, y_scale, z_scale) #self.room_coord_max[index]
                normlized_xyz[:, 1] = (data_batch[:, 1] - center[1]) / max(x_scale, y_scale, z_scale) #self.room_coord_max[index]
                normlized_xyz[:, 2] = (data_batch[:, 2] - center[2]) / max(x_scale, y_scale, z_scale) #self.room_coord_max[index]
                #data_batch[:, 0] = data_batch[:, 0] - center[0]
                #data_batch[:, 1] = data_batch[:, 1] - center[1]
                #data_batch[:, 2] = data_batch[:, 2] - center[2]
                #data_batch = np.concatenate((normlized_xyz, data_batch), axis=1)
                data_batch = normlized_xyz
                label_batch = labels[point_idxs].astype(int)
                batch_weight = self.labelweights[label_batch]

                data_room = np.vstack([data_room, data_batch]) if data_room.size else data_batch
                label_room = np.hstack([label_room, label_batch]) if label_room.size else label_batch
                sample_weight = np.hstack([sample_weight, batch_weight]) if label_room.size else batch_weight
                index_room = np.hstack([index_room, point_idxs]) if index_room.size else point_idxs
        if data_room.shape[0]!=0:
            data_room = data_room.reshape((-1, self.block_points, data_room.shape[1]))
            label_room = label_room.reshape((-1, self.block_points))
            sample_weight = sample_weight.reshape((-1, self.block_points))
            index_room = index_room.reshape((-1, self.block_points))
        return data_room, label_room, sample_weight, index_room

    def __len__(self):
        return len(self.scene_points_list)



class READ_RC_flexible():
    # prepare to give prediction on each points
    def __init__(self, file_list):
        super().__init__()
        self.file_list = file_list
        file_names = file_list
        self.sample_points, self.sample_labels = [], []
        self.scale = []
        num_point_all = []
        labelweights = np.zeros(10)

        for file_path in tqdm(file_names, total=len(file_names)):
            file_data = np.load(file_path, allow_pickle=True)  # xyz,label, N*4

            points, labels = file_data[:,:3], file_data[:,3]

            labelweights[:] = 1

            coord_min, coord_max = np.amin(points, axis=0)[:3], np.amax(points, axis=0)[:3]
            scale_x, scale_y, scale_z = coord_max - coord_min
            self.scale.append(max(scale_x, scale_y, scale_z))

            self.sample_points.append(points), self.sample_labels.append(labels)
            #self.sample_coord_min.append(coord_min), self.sample_coord_max.append(coord_max)
            num_point_all.append(labels.size)
        labelweights = labelweights.astype(np.float32)
        labelweights = labelweights / np.sum(labelweights)
        self.labelweights = np.power(np.amax(labelweights) / labelweights, 1 / 3.0)
        #print(self.labelweights)
        #sample_prob = num_point_all / np.sum(num_point_all)
        #num_iter = int(np.sum(num_point_all) * sample_rate / num_point)
        room_idxs = [index for index in range(len(file_names))]
        #room_idxs = []
        #for index in range(len(rooms_split)):
        #    room_idxs.extend([index] * int(round(sample_prob[index] * num_iter)))
        self.room_idxs = np.array(room_idxs)
        print("Totally {} samples in data set.".format(len(self.room_idxs)))

    def __getitem__(self, idx):
        room_idx = self.room_idxs[idx]
        points = self.sample_points[room_idx]   # N * 3
        labels = self.sample_labels[room_idx]   # N
        N_points = points.shape[0]

        selected_points = points

        # normalize
        current_points = np.zeros((len(selected_points), 6))  # num_point * 6, normalied_x, normalized_y, normalized_z, dx, dy, dz
        center = np.mean(points, axis=0)
        current_points[:, 0] = (selected_points[:, 0]-center[0]) / self.scale[idx] #(self.sample_coord_max[idx]-self.sample_coord_min[idx])
        current_points[:, 1] = (selected_points[:, 1]-center[1]) / self.scale[idx] #(self.sample_coord_max[idx]-self.sample_coord_min[idx])
        current_points[:, 2] = (selected_points[:, 2]-center[2]) / self.scale[idx] #(self.sample_coord_max[idx]-self.sample_coord_min[idx])
        current_points[:, 3] = selected_points[:, 0]-center[0]
        current_points[:, 4] = selected_points[:, 1]-center[1]
        current_points[:, 5] = selected_points[:, 2]-center[2]
        current_labels = labels
        return current_points, current_labels

    def __len__(self):
        return len(self.sample_labels)#len(self.room_idxs)


if __name__ == '__main__':
    data_root = '/data/yxu/PointNonLocal/data/stanford_indoor3d/'
    num_point, test_area, block_size, sample_rate = 4096, 5, 1.0, 0.01

    point_data = S3DISDataset(split='train', data_root=data_root, num_point=num_point, test_area=test_area, block_size=block_size, sample_rate=sample_rate, transform=None)
    print('point data size:', point_data.__len__())
    print('point data 0 shape:', point_data.__getitem__(0)[0].shape)
    print('point label 0 shape:', point_data.__getitem__(0)[1].shape)
    import torch, time, random
    manual_seed = 123
    random.seed(manual_seed)
    np.random.seed(manual_seed)
    torch.manual_seed(manual_seed)
    torch.cuda.manual_seed_all(manual_seed)
    def worker_init_fn(worker_id):
        random.seed(manual_seed + worker_id)
    train_loader = torch.utils.data.DataLoader(point_data, batch_size=16, shuffle=True, num_workers=16, pin_memory=True, worker_init_fn=worker_init_fn)
    for idx in range(4):
        end = time.time()
        for i, (input, target) in enumerate(train_loader):
            print('time: {}/{}--{}'.format(i+1, len(train_loader), time.time() - end))
            end = time.time()
