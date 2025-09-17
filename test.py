import numpy as np
import torch
from tqdm import tqdm
from configs import Config
from models.dpfan import DPFAN
from utils.data_loader import load_data
from utils.metrics import calculate_metrics
from utils._tsad_adjustment import point_adjustment
from utils.filter import filter
from utils.reco_con_dis_0802 import reco

def main(config):
    # 加载数据
    _, _, test_loader = load_data(config)

    if Config.dataset == "SDC":
        discrete_idx, continuous_idx = reco()
    elif Config.dataset == "SMAP":
        discrete_idx = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
                    , 21, 22, 23,24]      # 离散特征索引
        continuous_idx = [0]  # 连续特征索引
    elif Config.dataset == "SMD":
        discrete_idx, continuous_idx = reco()
    elif Config.dataset == "PSM":
        discrete_idx = [21]      # 离散特征索引
        continuous_idx = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,22,23,24]  # 连续特征索引
    
    # 初始化模型
    if Config.model == "DPFAN":
        model = DPFAN(
            discrete_idx = discrete_idx,
            continuous_idx = continuous_idx,
            seq_len = Config.seq_len,
            pred_len = Config.pred_len,
            enc_in = len(discrete_idx)+len(continuous_idx),  # 模型原始输入维度（特征数）
            d_model=Config.d_model,
            d_ff=Config.d_ff,
            top_k=Config.top_k,
            num_kernels=Config.num_kernels, 
            e_layers=Config.e_layers, 
            dropout=Config.dropout
        ).to(config.device)
    else: 
        print("未识别方法！")
    
    # 加载训练好的模型
    model.load_state_dict(torch.load(config.model_save_path))
    model.eval()
    
    # 收集结果
    all_scores = []
    all_labels = []
    
    with torch.no_grad():
        test_bar = tqdm(test_loader, desc="测试中")
        for inputs, labels in test_bar:
            inputs = inputs.to(config.device)
            
            # 前向传播
            recon = model(inputs)
            
            # 计算每个时间点的MSE (batch, window, features)
            mse_per_timestep = torch.mean((recon - inputs) ** 2, dim=-1)  # [B, T]
            
            # 只取每个窗口的第一个时间点的MSE作为异常分数
            first_timestep_scores = mse_per_timestep[:, 0]  # [B]
            
            # 收集当前batch的结果
            all_scores.extend(first_timestep_scores.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # 转换结果
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    
    # 计算指标
    metrics = calculate_metrics(
        all_labels,
        all_scores
    )
    
    adj_scores = point_adjustment(all_labels, all_scores)
    adj_metrics = calculate_metrics(all_labels, adj_scores)
    
    # 打印结果
    # print("\n测试结果:")
    # print(f"Precision: {metrics['precision']:.4f}")
    # print(f"Recall: {metrics['recall']:.4f}")
    # print(f"F1 Score: {metrics['f1']:.4f}")
    # print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
    
    print("\n测试结果:")
    print(f"Precision: {adj_metrics['precision']:.4f}")
    print(f"Recall: {adj_metrics['recall']:.4f}")
    print(f"F1 Score: {adj_metrics['f1']:.4f}")
    print(f"AUC-ROC: {adj_metrics['auc_roc']:.4f}")
    
    # 保存结果
    with open(f'{Config.dataset}_results.txt', 'w') as f:
        # f.write("测试结果:\n")
        # f.write(f"Precision: {metrics['precision']:.4f}\n")
        # f.write(f"Recall: {metrics['recall']:.4f}\n")
        # f.write(f"F1 Score: {metrics['f1']:.4f}\n")
        # f.write(f"AUC-ROC: {metrics['auc_roc']:.4f}\n\n")
        
        f.write("测试结果:\n")
        f.write(f"Precision: {adj_metrics['precision']:.4f}\n")
        f.write(f"Recall: {adj_metrics['recall']:.4f}\n")
        f.write(f"F1 Score: {adj_metrics['f1']:.4f}\n")
        f.write(f"AUC-ROC: {adj_metrics['auc_roc']:.4f}\n")
    
    print(f"结果已保存到 {Config.dataset}_results.txt")

if __name__ == "__main__":
    main(Config)
