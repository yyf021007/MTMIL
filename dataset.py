import numpy as np
import torch
import csv
import os
import torch.nn as nn
import torch.optim as optim
import h5py
from tqdm import tqdm
import pandas as pd
from torch.utils.data import Dataset, DataLoader
# from trident.slide_encoder_models import ABMILSlideEncoder, CHIEFSlideEncoder
from model.TransMIL import TransMIL
from sklearn.metrics import roc_auc_score, accuracy_score
from functools import lru_cache
from collections import defaultdict


import random
from pathlib import Path
import torch.utils.data as data
from torch.utils.data import dataloader


class GastricSurvivalDataset(Dataset):
    def __init__(self, feats_paths, df, split, num_features=4000, seed=42):
        self.df = df[df["split"] == split]
        self.feats_paths = feats_paths
        self.split = split
        self.num_features = num_features
        self.seed = seed
        self.slide_info = []
        
        # 构建slide_id到dataset的映射字典
        self.slide_to_dataset = self.df.groupby('slide_id')['dataset'].first().to_dict()
        
        # 预加载所有特征到内存
        self.feature_cache = self._preload_features()
        
        # 预存生存分析元数据
        for _, row in self.df.iterrows():
            self.slide_info.append({
                'slide_id': row['slide_id'],
                'time': torch.tensor(row['months'], dtype=torch.float32),
                'event': torch.tensor(row['status'], dtype=torch.float32)
            })


    def _preload_features(self):
        """保持原有特征预加载逻辑不变"""
        cache = {}
        unique_slides = self.df.slide_id.unique()
        
        print(f"Preloading {len(unique_slides)} slides into memory...")
        for slide_id in tqdm(unique_slides):
            dataset_name = self.slide_to_dataset[slide_id]
            h5_path = os.path.join(self.feats_paths[dataset_name], f"{slide_id}.h5")
            
            with h5py.File(h5_path, "r") as f:
                features = torch.from_numpy(f["features"][:].astype(np.float16))
                
            cache[slide_id] = features
            
        return cache

    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        info = self.slide_info[idx]
        slide_id = info['slide_id']
        
        # 获取特征并转换精度
        features = self.feature_cache[slide_id].clone().float()  # 转换为float32
        
        if self.split == 'train':
            # 保持特征采样逻辑
            num_available = features.shape[0]
            generator = torch.Generator().manual_seed(self.seed + idx)
            
            if num_available >= self.num_features:
                indices = torch.randperm(num_available, generator=generator)[:self.num_features]
            else:
                indices = torch.randint(num_available, (self.num_features,), generator=generator)
            
            features = features[indices]
            

        return {
            'features': features,
            'time': info['time'],
            'event': info['event']
        }