import sys
import os
print(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import datetime
import torch.nn.functional as F 
import h5py
from tqdm import tqdm
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import label_binarize
from lifelines.utils import concordance_index
# 导入更新后的模型
from model.enhanced_models import EnhancedTransMIL

# 设备配置
device = torch.device("cuda:6" if torch.cuda.is_available() else "cpu")

# 全局配置（保持不变）
TASK_CONFIG = {
    'fenzi': {'type': 'classification', 'label_column': 'fenzi', 'num_classes': 4},
    'weixing': {'type': 'classification', 'label_column': 'weixing', 'num_classes': 2},
    'cancer': {'type': 'classification', 'label_column': 'cancer', 'num_classes': 2},
    'p53': {'type': 'classification', 'label_column': 'p53', 'num_classes': 2},
    'prognosis': {'type': 'survival', 'time_column': 'months', 'event_column': 'status'}
}

# 数据集类
from collections import OrderedDict

class UnifiedDataset(Dataset):
    def __init__(self, feats_paths, df_dict, split, num_features=512, seed=99, 
                 max_preload=2000, show_progress=True):
        self.dfs = {task: df[df["split"] == split].copy() for task, df in df_dict.items()}
        self.split = split
        self.feats_paths = feats_paths
        self.num_features = num_features
        self.seed = seed
        self.slide_info = []
        self._build_unified_index()
        
        self.max_preload = max_preload
        self.show_progress = show_progress
        self.feature_cache = {}
        
        self._preload_features()

    def _preload_features(self):
        total = min(len(self.slide_info), self.max_preload)
        if total == 0:
            return

        sample_size = self.num_features * 2
        mem_usage = total * sample_size / 1024**2
        print(f"预计内存占用: {mem_usage:.2f}MB") if self.show_progress else None

        progress = tqdm(total=total, desc="预加载特征") if self.show_progress else None
        
        for idx in range(total):
            info = self.slide_info[idx]
            h5_path = self._get_h5_path(info)
            
            with h5py.File(h5_path, "r") as f:
                features = torch.from_numpy(f["features"][:].astype(np.float16))
            
            # if features.shape[0] >= self.num_features:
            #     indices = torch.randperm(features.shape[0])[:self.num_features]
            # else:
            #     indices = torch.randint(features.shape[0], (self.num_features,))
            
            # self.feature_cache[idx] = features[indices]

            self.feature_cache[idx] = features
            
            if progress:
                progress.update(1)
                progress.set_postfix_str(f"已加载 {idx+1}/{total} | 内存: {mem_usage:.1f}MB")
        
        if progress:
            progress.close()

    def _build_unified_index(self):
        for task, df in self.dfs.items():
            for _, row in df.iterrows():
                self.slide_info.append({
                    'slide_id': row['slide_id'],
                    'task': task,
                    'label': row[TASK_CONFIG[task]['label_column']] if 'classification' in TASK_CONFIG[task]['type'] else -1,
                    'time': row[TASK_CONFIG['prognosis']['time_column']] if task == 'prognosis' else 0,
                    'event': row[TASK_CONFIG['prognosis']['event_column']] if task == 'prognosis' else 0,
                    'dataset': row['dataset']
                })

    def __len__(self):
        return len(self.slide_info)

    def _get_h5_path(self, info):
        return os.path.join(self.feats_paths[info['dataset']], f"{info['slide_id']}.h5")

    def __getitem__(self, idx):
        info = self.slide_info[idx]
        
        if idx in self.feature_cache:
            features = self.feature_cache[idx]
        else:
            h5_path = self._get_h5_path(info)
            with h5py.File(h5_path, "r") as f:
                features = torch.from_numpy(f["features"][:].astype(np.float16))
            
        # if self.split == 'train':
        if features.shape[0] >= self.num_features:
            indices = torch.randperm(features.shape[0])[:self.num_features]
        else:
            indices = torch.randint(features.shape[0], (self.num_features,))
        features = features[indices]
        
        features = features.to(torch.float16)
        
        task_type = 'classification' if info['task'] in ['fenzi', 'weixing', 'cancer', 'p53'] else 'survival'
        
        label = torch.tensor(info['label'], dtype=torch.long) if task_type == 'classification' else torch.tensor(-1, dtype=torch.long)
        time = torch.tensor(info['time'], dtype=torch.float32) if task_type == 'survival' else torch.tensor(0.0, dtype=torch.float32)
        event = torch.tensor(info['event'], dtype=torch.float32) if task_type == 'survival' else torch.tensor(0.0, dtype=torch.float32)
        
        return {
            'features': features,
            'task_type': task_type,
            'label': label,
            'time': time,
            'event': event,
            'task_name': info['task']
        }


# 数据集类保持不变，但collate函数需要小修改
def collate_unified_enhanced(batch):
    collated = {
        'features': torch.stack([item['features'] for item in batch]),
        'task_type': [item['task_type'] for item in batch],
        'label': torch.stack([item['label'] for item in batch]),
        'task_name': [item['task_name'] for item in batch],
        'time': torch.stack([item['time'] for item in batch]),
        'event': torch.stack([item['event'] for item in batch])
    }
    return collated


# 更新的统一模型
class EnhancedUnifiedModel(nn.Module):
    def __init__(self, input_dim=512, num_tasks=5):
        super().__init__()
        # 使用增强的TransMIL
        self.feature_encoder = EnhancedTransMIL(num_tasks=num_tasks)
        
        # 任务特定的分类头（保持原有结构）
        self.classifiers = nn.ModuleDict({
            'fenzi': nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(input_dim, 256),
                nn.LeakyReLU(),
                nn.Linear(256, 4)
            ),
            'weixing': nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(input_dim, 256),
                nn.LeakyReLU(),
                nn.Linear(256, 2)
            ),
            'cancer': nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(input_dim, 256),
                nn.LeakyReLU(),
                nn.Linear(256, 2)
            ),
            'p53': nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(input_dim, 256),
                nn.LeakyReLU(),
                nn.Linear(256, 2)
            )
        })
        
        # 预后任务头
        self.survival_head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(input_dim, 256),
            nn.ELU(),
            nn.Linear(256, 1)
        )

    def forward(self, x, task_names=None):
        # 传递任务信息到编码器
        features = self.feature_encoder(x, device, task_names)
        
        # 初始化输出
        cls_outputs = {}
        survival_score = None
        
        # 并行计算所有任务头
        for task in ['fenzi', 'weixing', 'cancer', 'p53']:
            cls_outputs[task] = self.classifiers[task](features)
        
        survival_score = self.survival_head(features)
        
        return cls_outputs, survival_score

# Cox损失函数
class CoxPHLoss(nn.Module):
    def forward(self, risks, events, times):
        # 维度验证
        # assert risks.dim() == 2, f"风险分数应为1D张量，当前维度：{risks.shape}"
        # assert times.dim() == 1, f"时间应为1D张量，当前维度：{times.shape}"
        # assert events.dim() == 1, f"事件应为1D张量，当前维度：{events.shape}"
        
        event_mask = (events == 1)
        if not event_mask.any():
            return torch.zeros(1, device=risks.device, requires_grad=True)
        
        # loss = 0.0
        loss = torch.tensor(0.0, device=device, requires_grad=True)
        valid_count = 0
        for i in torch.where(event_mask)[0]:
            ti = times[i].item()
            at_risk = (times >= ti)
            
            if not at_risk.any():
                continue
                
            selected_risks = risks[at_risk]
            if selected_risks.dim() == 0:
                selected_risks = selected_risks.unsqueeze(0)
                
            sum_risk = torch.logsumexp(selected_risks, dim=0)
            loss =loss+ (risks[i] - sum_risk)
            valid_count += 1
            
        if valid_count == 0:
            # return torch.zeros(1, device=risks.device, requires_grad=True)
            return torch.tensor(0.0, device=risks.device, requires_grad=True)  # 注意：shape=[]
            
        return -loss / valid_count

# 增强的训练函数
def train_unified_enhanced():
    # 初始化日志文件
    log_dir = '/data/yyf/Net/result/log_enhanced'
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(log_dir, f'training_log_enhanced_{timestamp}.csv')
    
    # 定义CSV表头
    fieldnames = ['epoch', 'train_loss', 
                  'fenzi/acc', 'fenzi/auc', 
                  'weixing/acc', 'weixing/auc',
                  'cancer/acc', 'cancer/auc',
                  'p53/acc', 'p53/auc',
                  'prognosis/cindex',
                  'learning_rate']

    # 写入表头
    with open(csv_path, mode='w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

    # 初始化增强模型
    model = EnhancedUnifiedModel(input_dim=512, num_tasks=5).to(device)
    
    # # 数据加载（保持原有逻辑）
    # df_fenzi = pd.read_csv('/data/yyf/Net/dataset/ru_zhijie/ruxianai_601.csv').assign(dataset='dataset1')
    # df_weixing = pd.read_csv('/data/yyf/Net/dataset/jiechangzhiai/jiechangzhiai_split.csv').assign(dataset='dataset2')
    # df_prognosis = pd.read_csv('/data/yyf/Net/dataset/weiai/weiai_423.csv').assign(dataset='dataset3')
    # # df_cancer1 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_BRCA_random_split.csv').assign(dataset='dataset4')
    # # df_cancer2 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_COAD_random_split.csv').assign(dataset='dataset5')
    # # df_cancer3 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_OV_random_split.csv').assign(dataset='dataset6')
    # df_cancer1 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_COAD_complete_data.csv').assign(dataset='dataset4')
    # df_cancer2 = pd.read_csv('/data/yyf/Net/dataset/tcga/camelyon16.csv').assign(dataset='dataset5')
    # # df_cancer3 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_LUAD.csv').assign(dataset='dataset6')
    # df_p53 = pd.read_csv('/data/yyf/Net/dataset/P53/p53_split.csv').assign(dataset='dataset7')
    # df_cancer = pd.concat([df_cancer1, df_cancer2])
    
    # print("总数据数量为：", df_fenzi.shape[0]+df_weixing.shape[0]+df_prognosis.shape[0]+df_cancer.shape[0]+df_p53.shape[0])

    # feats_paths = {
    #     'dataset1': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/ruxianai/',
    #     'dataset2': '/mnt/gemlab_data_2/User_database/yangyefeng/medical_image/trident_processed/jiechangzhiai/features_wai_ben/',
    #     'dataset3': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/weiai/20x_256px_0px_overlap/features_uni_v1/',
    #     # 'dataset4': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_BRCA/20x_256px_0px_overlap/features_uni_v1/',
    #     # 'dataset5': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_COAD/20x_256px_0px_overlap/features_uni_v1/',
    #     # 'dataset6': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_OV/20x_256px_0px_overlap/features_uni_v1/',
    #     'dataset4': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_COAD/20x_256px_0px_overlap/features_uni_v1/',
    #     'dataset5': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/camelyon16/',
    #     # 'dataset6': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_LUAD/20x_256px_0px_overlap/features_uni_v1/',
    #     'dataset7': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/P53/20x_256px_0px_overlap/features_uni_v1_p53/'
    # }

    # 数据加载（保持原有逻辑）
    df_fenzi = pd.read_csv('/data/yyf/Net/dataset/ru_zhijie/ruxianai_601.csv').assign(dataset='dataset1')
    # df_fenzi = pd.read_csv('/data/yyf/Net/dataset/huigu/ru_huigu_test.csv').assign(dataset='dataset1')
    df_weixing = pd.read_csv('/data/yyf/Net/dataset/jiechangzhiai/jiechangzhiai_split.csv').assign(dataset='dataset2')
    df_prognosis = pd.read_csv('/data/yyf/Net/dataset/weiai/weiai_423.csv').assign(dataset='dataset3')
    # df_cancer1 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_BRCA_random_split.csv').assign(dataset='dataset4')
    # df_cancer2 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_COAD_random_split.csv').assign(dataset='dataset5')
    # df_cancer3 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_OV_random_split.csv').assign(dataset='dataset6')
    df_cancer1 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_COAD_complete_data.csv').assign(dataset='dataset4')
    df_cancer2 = pd.read_csv('/data/yyf/Net/dataset/tcga/camelyon16.csv').assign(dataset='dataset5')
    # df_cancer3 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_LUAD.csv').assign(dataset='dataset6')
    df_p53 = pd.read_csv('/data/yyf/Net/dataset/P53/p53_split.csv').assign(dataset='dataset7')
    df_cancer = pd.concat([df_cancer1, df_cancer2])
    
    print("总数据数量为：", df_fenzi.shape[0]+df_weixing.shape[0]+df_prognosis.shape[0]+df_cancer.shape[0]+df_p53.shape[0])

    feats_paths = {
        'dataset1': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/ruxianai/',
        # 'dataset1': '/mnt/gemlab_data_2/User_database/yangyefeng/medical_image/trident_processed/ruxianai_huigu/20x_256px_0px_overlap/features_uni_v1',
        'dataset2': '/mnt/gemlab_data_2/User_database/yangyefeng/medical_image/trident_processed/jiechangzhiai/features_wai_ben/',
        'dataset3': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/weiai/20x_256px_0px_overlap/features_uni_v1/',
        # 'dataset4': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_BRCA/20x_256px_0px_overlap/features_uni_v1/',
        # 'dataset5': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_COAD/20x_256px_0px_overlap/features_uni_v1/',
        # 'dataset6': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_OV/20x_256px_0px_overlap/features_uni_v1/',
        'dataset4': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_COAD/20x_256px_0px_overlap/features_uni_v1/',
        'dataset5': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/camelyon16/',
        # 'dataset6': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_LUAD/20x_256px_0px_overlap/features_uni_v1/',
        'dataset7': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/P53/20x_256px_0px_overlap/features_uni_v1_p53/'
    }

    #     # 数据加载
    # df_fenzi = pd.read_csv('/data/yyf/Net/dataset/ru_zhijie/ruxianai_601_example.csv').assign(dataset='dataset1')
    # df_weixing = pd.read_csv('/data/yyf/Net/dataset/jiechangzhiai/jiechangzhiai_split_example.csv').assign(dataset='dataset2')
    # df_prognosis = pd.read_csv('/data/yyf/Net/dataset/weiai/weiai_423_example.csv').assign(dataset='dataset3')
    # df_cancer = pd.read_csv('/data/yyf/Net/dataset/tcga/camelyon.csv').assign(dataset='dataset8')
    # df_p53 = pd.read_csv('/data/yyf/Net/dataset/P53/p53_split_example.csv').assign(dataset='dataset9')
    
    # print("总数据数量为：", df_fenzi.shape[0]+df_weixing.shape[0]+df_prognosis.shape[0]+df_cancer.shape[0]+df_p53.shape[0])

    # feats_paths = {
    #     'dataset1': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/ruxianai/',
    #     'dataset2': '/mnt/gemlab_data_2/User_database/yangyefeng/medical_image/trident_processed/jiechangzhiai/features_wai_ben/',
    #     'dataset3': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/weiai/20x_256px_0px_overlap/features_uni_v1/',
    #     'dataset8': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/camelyon16/',
    #     'dataset9': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/P53/20x_256px_0px_overlap/features_uni_v1_p53/'
    # }

    # # 数据加载
    # df_fenzi = pd.read_csv('/data/yyf/Net/dataset/ru_zhijie/ruxianai_601_example.csv').assign(dataset='dataset1')
    # df_weixing = pd.read_csv('/data/yyf/Net/dataset/jiechangzhiai/jiechangzhiai_split_example.csv').assign(dataset='dataset2')
    # df_prognosis = pd.read_csv('/data/yyf/Net/dataset/weiai/weiai_423_example.csv').assign(dataset='dataset3')
    # # df_cancer1 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_BRCA_random_split.csv').assign(dataset='dataset4')
    # # df_cancer2 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_COAD_random_split.csv').assign(dataset='dataset5')
    # # df_cancer3 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_OV_random_split.csv').assign(dataset='dataset6')
    # # df_cancer4 = pd.read_csv('/data/yyf/Net/dataset/tcga/TCGA_PRAD_random_split.csv').assign(dataset='dataset7')
    # df_cancer = pd.read_csv('/data/yyf/Net/dataset/tcga/camelyon.csv').assign(dataset='dataset8')
    # df_p53 = pd.read_csv('/data/yyf/Net/dataset/P53/p53_split_example.csv').assign(dataset='dataset9')
    # # df_cancer = pd.concat([df_cancer1, df_cancer2, df_cancer3, df_cancer4, df_cancer5])
    
    # print("总数据数量为：", df_fenzi.shape[0]+df_weixing.shape[0]+df_prognosis.shape[0]+df_cancer.shape[0]+df_p53.shape[0])

    # feats_paths = {
    #     'dataset1': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/ruxianai/',
    #     'dataset2': '/mnt/gemlab_data_2/User_database/yangyefeng/medical_image/trident_processed/jiechangzhiai/features_wai_ben/',
    #     'dataset3': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/weiai/20x_256px_0px_overlap/features_uni_v1/',
    #     # 'dataset4': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_BRCA/20x_256px_0px_overlap/features_uni_v1/',
    #     # 'dataset5': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_COAD/20x_256px_0px_overlap/features_uni_v1/',
    #     # 'dataset6': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_OV/20x_256px_0px_overlap/features_uni_v1/',
    #     # 'dataset7': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/TCGA_PRAD/20x_256px_0px_overlap/features_uni_v1/',
    #     'dataset8': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/camelyon16/',
    #     'dataset9': '/mnt/gemlab_data_3/User_database/yangyefeng/medical_image/process/P53/20x_256px_0px_overlap/features_uni_v1_p53/'
    # }


    # 使用原有的数据集类
    train_dataset = UnifiedDataset(
        feats_paths=feats_paths,
        df_dict={'fenzi': df_fenzi, 'weixing': df_weixing, 'prognosis': df_prognosis, 'cancer': df_cancer, 'p53': df_p53},
        split='train',
    )

    val_dataset = UnifiedDataset(
        feats_paths=feats_paths,
        df_dict={'fenzi': df_fenzi, 'weixing': df_weixing, 'prognosis': df_prognosis, 'cancer': df_cancer, 'p53': df_p53},
        split='val',
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=8,
        collate_fn=collate_unified_enhanced,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        num_workers=8,
        collate_fn=collate_unified_enhanced
    )
    
    # 优化器配置（使用不同的学习率策略）
    # 为TADFR模块使用较小的学习率
    tadfr_params = []
    other_params = []
    for name, param in model.named_parameters():
        if 'tadfr' in name.lower():
            tadfr_params.append(param)
        else:
            other_params.append(param)
    
    optimizer = optim.AdamW([
        {'params': tadfr_params, 'lr': 1e-5},  # TADFR模块使用较小学习率
        {'params': other_params, 'lr': 2e-5}
    ], weight_decay=1e-4)
    
    # 使用余弦退火学习率调度
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=3, factor=0.5)

    best_scores = {
        'fenzi': 0,
        'weixing': 0,
        'cancer': 0,
        'p53': 0,
        'prognosis': 0
    }

    start_epoch = 0
    best_score = 0
    
    # 损失函数（添加标签平滑）
    cls_criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    cox_criterion = CoxPHLoss()
    
    # 训练循环
    for epoch in range(start_epoch, 60):  # 增加训练轮数
        model.train()
        total_loss = 0
        batch_count = 0
        
        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}'):
            # 数据转移
            features = {'features': batch['features'].to(device)}
            task_types = batch['task_type']
            task_names = batch['task_name']
            
            # 前向传播（传递任务信息）
            optimizer.zero_grad()
            cls_outputs, survival_scores = model(features, task_names)
            
            # 初始化损失
            loss = torch.tensor(0.0, device=device, requires_grad=True)
            
            # 创建任务掩码
            fenzi_mask = torch.tensor(
                [(tt == 'classification' and tn == 'fenzi') for tt, tn in zip(task_types, task_names)],
                device='cpu'
            )
            weixing_mask = torch.tensor(
                [(tt == 'classification' and tn == 'weixing') for tt, tn in zip(task_types, task_names)],
                device='cpu'
            )
            cancer_mask = torch.tensor(
                [(tt == 'classification' and tn == 'cancer') for tt, tn in zip(task_types, task_names)],
                device='cpu'
            )
            p53_mask = torch.tensor(
                [(tt == 'classification' and tn == 'p53') for tt, tn in zip(task_types, task_names)],
                device='cpu'
            )

            # 计算各任务损失（保持原有逻辑）
            if fenzi_mask.any():
                fenzi_logits = cls_outputs['fenzi'][fenzi_mask.to(device)]
                fenzi_labels = batch['label'][fenzi_mask].to(device)
                loss = loss + cls_criterion(fenzi_logits, fenzi_labels)

            if weixing_mask.any():
                weixing_logits = cls_outputs['weixing'][weixing_mask.to(device)]
                weixing_labels = batch['label'][weixing_mask].to(device)
                loss = loss + cls_criterion(weixing_logits, weixing_labels)
            
            if cancer_mask.any():
                cancer_logits = cls_outputs['cancer'][cancer_mask.to(device)]
                cancer_labels = batch['label'][cancer_mask].to(device)
                loss = loss + cls_criterion(cancer_logits, cancer_labels)

            if p53_mask.any():
                p53_logits = cls_outputs['p53'][p53_mask.to(device)]
                p53_labels = batch['label'][p53_mask].to(device)
                loss = loss + cls_criterion(p53_logits, p53_labels)
            
            # 生存任务处理
            surv_mask = torch.tensor(
                [tt == 'survival' for tt in task_types],
                device='cpu'
            )
            if surv_mask.any() and (survival_scores is not None):
                surv_scores = survival_scores[surv_mask.to(device)]
                surv_events = batch['event'][surv_mask].to(device)
                surv_times = batch['time'][surv_mask].to(device)
                
                if surv_events.sum() > 0 and surv_scores.numel() > 0:
                    cox_loss = cox_criterion(surv_scores, surv_events, surv_times)
                    loss = loss + 0.5 * cox_loss
            
            # 反向传播
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
                batch_count += 1
        
        # 学习率调度
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # 验证
        val_metrics = validate_unified_enhanced(model, val_loader)

        # 构造数据行
        row_data = {
            'epoch': epoch + 1,
            'train_loss': total_loss / batch_count,
            'learning_rate': current_lr,
            **val_metrics
        }
        
        # 写入CSV
        with open(csv_path, mode='a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writerow(row_data)

        print(f"Epoch {epoch+1}")
        print(f"Train Loss: {total_loss/batch_count:.4f}")
        print(f"Learning Rate: {current_lr:.6f}")
        print(f"Validation Metrics: {val_metrics}")
        
        # 保存最佳模型
        current_score = (
            val_metrics['fenzi/acc'] * 0.2 + 
            val_metrics['weixing/auc'] * 0.2 + 
            # val_metrics['cancer/acc'] * 0.2 + 
            val_metrics['p53/auc'] * 0.2 + 
            val_metrics['prognosis/cindex'] * 0.2
        )

        # scheduler.step(current_score)

        if current_score > best_score:
            print("-------------------- Saving Best Model -------------------")
            best_score = current_score
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_score': best_score,
                'val_metrics': val_metrics
            }, '/data/yyf/Net/result/final_save/best_unified_model_enhanced_0127.pth')
        
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f'/data/yyf/Net/result/final_save/epoch{epoch}_unified_model_enhanced_0127.pth')
        
        # 保存最新模型
        torch.save(model.state_dict(), '/data/yyf/Net/result/final_save/last_unified_model_enhanced_0127.pth')

        # 为每个任务保存最佳模型
        for task in ['fenzi', 'weixing', 'cancer', 'p53', 'prognosis']:
            metric = f'{task}/acc' if task != 'prognosis' else f'{task}/cindex'
            if val_metrics[metric] > best_scores[task]:
                best_scores[task] = val_metrics[metric]
                torch.save(model.state_dict(), f'/data/yyf/Net/result/enhanced_single/best_{task}_model_enhanced.pth')

def validate_unified_enhanced(model, loader):
    model.eval()
    metrics = {
        'fenzi': {'probs': [], 'labels': []},
        'weixing': {'probs': [], 'labels': []},
        'cancer': {'probs': [], 'labels': []},
        'p53': {'probs': [], 'labels': []},
        'prognosis': {'scores': [], 'times': [], 'events': []}
    }
    
    with torch.no_grad():
        for batch in tqdm(loader, desc='Validation'):
            features = {'features': batch['features'].to(device)}
            task_names = batch['task_name']
            
            # 前向传播（传递任务信息）
            cls_logits, survival_scores = model(features, task_names)
            
            # 处理生存分数维度
            survival_scores = survival_scores.squeeze(-1)
            
            # 逐样本处理
            for i in range(len(batch['task_type'])):
                task_type = batch['task_type'][i]
                task_name = batch['task_name'][i]
                
                # 分类任务处理
                if task_type == 'classification' and task_name in ['fenzi', 'weixing', 'cancer', 'p53']:
                    task_logits = cls_logits[task_name][i]
                    probs = torch.softmax(task_logits, dim=0)
                    metrics[task_name]['probs'].append(probs.cpu())
                    metrics[task_name]['labels'].append(batch['label'][i].item())
                
                # 生存任务处理
                elif task_type == 'survival':
                    metrics['prognosis']['scores'].append(survival_scores[i].item())
                    metrics['prognosis']['times'].append(batch['time'][i].item())
                    metrics['prognosis']['events'].append(batch['event'][i].item())
    
    # 计算指标
    results = {}
    
    # 分类指标计算
    for task in ['fenzi', 'weixing', 'cancer', 'p53']:
        if len(metrics[task]['labels']) > 0:
            try:
                probs = torch.stack(metrics[task]['probs'])
                labels = torch.tensor(metrics[task]['labels'])
                
                # 准确率
                preds = probs.argmax(dim=1)
                results[f'{task}/acc'] = accuracy_score(labels, preds)
                
                # AUC计算
                n_classes = TASK_CONFIG[task]['num_classes']
                if n_classes > 2:
                    y_true = label_binarize(labels, classes=range(n_classes))
                    results[f'{task}/auc'] = roc_auc_score(y_true, probs.numpy(), multi_class='ovr')
                else:
                    results[f'{task}/auc'] = roc_auc_score(labels, probs[:,1].numpy())
            except Exception as e:
                print(f"计算{task}指标时出错: {str(e)}")
                results[f'{task}/acc'] = 0.0
                results[f'{task}/auc'] = 0.0
        else:
            results[f'{task}/acc'] = 0.0
            results[f'{task}/auc'] = 0.0
    
    # 预后指标计算
    if len(metrics['prognosis']['times']) > 0:
        try:
            results['prognosis/cindex'] = concordance_index(
                event_times=np.array(metrics['prognosis']['times']),
                predicted_scores=-np.array(metrics['prognosis']['scores']),
                event_observed=np.array(metrics['prognosis']['events'])
            )
        except Exception as e:
            print(f"计算预后指标时出错: {str(e)}")
            results['prognosis/cindex'] = 0.0
    else:
        results['prognosis/cindex'] = 0.0
    
    return results

if __name__ == "__main__":
    train_unified_enhanced()
