import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import os
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# --- 1. 词典配置 ---
# 20种氨基酸 + Padding(-) + Start(<) + End(>)
AA_LIST = "-ACDEFGHIKLMNPQRSTVWY<>" 
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}
IDX_TO_AA = {i: aa for aa, i in AA_TO_IDX.items()}
VOCAB_SIZE = len(AA_LIST)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. 改进后的 Dataset 类 (解决 num_samples=0 问题) ---
import re

class CDR3Dataset(Dataset):
    def __init__(self, csv_path, embedding_path, max_len=32):
        print(f"--- 正在执行终极数据对齐 ---")
        
        # 1. 加载并强效清洗 .pt 文件的 Key
        raw_embeddings = torch.load(embedding_path)
        self.embeddings = {}
        for k, v in raw_embeddings.items():
            # 强行转字符串 -> 去空格 -> 转小写 -> 只取前4位
            clean_k = str(k).strip().lower()[:4]
            self.embeddings[clean_k] = v
            
        # 2. 加载并强效清洗 CSV 的 PDB 列
        self.df = pd.read_csv(csv_path).dropna(subset=['CDRH3', 'pdb'])
        # 同样：强行转字符串 -> 去空格 -> 转小写 -> 只取前4位
        self.df['pdb_match'] = self.df['pdb'].astype(str).str.strip().str.lower().str[:4]
        
        # 3. 诊断输出：如果还是 0，我们打印出字符的 ASCII 码，让隐形字符无处遁形
        valid_keys = set(self.embeddings.keys())
        match_mask = self.df['pdb_match'].isin(valid_keys)
        
        if not any(match_mask):
            print("\n[紧急诊断] 哪怕只取4位依然不匹配！")
            csv_val = self.df['pdb_match'].iloc[0]
            pt_val = list(valid_keys)[0]
            print(f"CSV 示例: '{csv_val}' | 字符编码: {[ord(c) for c in csv_val]}")
            print(f"PT  示例: '{pt_val}' | 字符编码: {[ord(c) for c in pt_val]}")
            raise ValueError("严重匹配故障：字符编码不一致。")

        # 4. 执行过滤
        self.df = self.df[match_mask].reset_index(drop=True)
        self.max_len = max_len
        print(f"匹配成功！有效样本数: {len(self.df)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq = '<' + str(row['CDRH3']).upper() + '>'
        tokens = [AA_TO_IDX.get(aa, 0) for aa in seq[:self.max_len]]
        tokens += [0] * (self.max_len - len(tokens))
        # 使用 4 位 Key 获取向量
        ag_vec = self.embeddings[row['pdb_match']]
        return torch.LongTensor(tokens), ag_vec


# --- 3. GRU-CVAE 模型定义 ---
class GRU_CVAE(nn.Module):
    def __init__(self, latent_dim=128, condition_dim=320): # 注意 8M 版是 320 维
        super(GRU_CVAE, self).__init__()
        self.latent_dim = latent_dim
        self.embed = nn.Embedding(VOCAB_SIZE, 64)
        
        # Encoder
        self.enc_rnn = nn.GRU(64 + condition_dim, 256, batch_first=True, bidirectional=True)
        self.fc_mu = nn.Linear(256 * 2, latent_dim)
        self.fc_logvar = nn.Linear(256 * 2, latent_dim)
        
        # Decoder
        self.dec_fc = nn.Linear(latent_dim + condition_dim, 256)
        self.dec_rnn = nn.GRU(64, 256, batch_first=True)
        self.fc_out = nn.Linear(256, VOCAB_SIZE)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, cond):
        B, T = x.size()
        # Encoding
        x_emb = self.embed(x)
        c_exp = cond.unsqueeze(1).expand(-1, T, -1)
        enc_inp = torch.cat([x_emb, c_exp], dim=-1)
        
        _, h = self.enc_rnn(enc_inp)
        h_flat = torch.cat([h[0], h[1]], dim=-1)
        mu, logvar = self.fc_mu(h_flat), self.fc_logvar(h_flat)
        
        z = self.reparameterize(mu, logvar)
        
        # Decoding
        z_cond = torch.cat([z, cond], dim=-1)
        h_dec = self.dec_fc(z_cond).unsqueeze(0)
        
        # Teacher Forcing: 预测序列的下一位
        recon, _ = self.dec_rnn(x_emb, h_dec)
        return self.fc_out(recon), mu, logvar

# --- 4. 损失函数 ---
def vae_loss_fn(recon_x, x, mu, logvar, beta=0.01):
    # CrossEntropy 错位预测: recon预测的是x的分布，对比 x[:, 1:]
    recon_loss = F.cross_entropy(recon_x[:, :-1, :].reshape(-1, VOCAB_SIZE), 
                                 x[:, 1:].reshape(-1), ignore_index=0)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return recon_loss + beta * kl_loss, recon_loss, kl_loss

# --- 5. 训练主函数 ---
def train():
    # 配置路径
    CSV_FILE = 'result_cdrh3.csv'
    PT_FILE = 'antigen_embeddings_8m.pt' # 确保文件名正确
    
    # 实例化数据加载
    try:
        dataset = CDR3Dataset(CSV_FILE, PT_FILE)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
    except Exception as e:
        print(f"加载失败: {e}")
        return

    # 初始化模型与优化器
    model = GRU_CVAE(latent_dim=128, condition_dim=320).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    print(f"\n开始在设备 {device} 上训练...")
    
    for epoch in range(1, 101):
        model.train()
        total_loss, total_r, total_k = 0, 0, 0
        
        for x, cond in loader:
            x, cond = x.to(device), cond.to(device)
            
            optimizer.zero_grad()
            recon, mu, logvar = model(x, cond)
            loss, r_l, k_l = vae_loss_fn(recon, x, mu, logvar)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_r += r_l.item()
            total_k += k_l.item()
            
        if epoch % 10 == 0 or epoch == 1:
            avg_loss = total_loss / len(loader)
            print(f"Epoch {epoch:3d} | Total Loss: {avg_loss:.4f} | Recon: {total_r/len(loader):.4f} | KL: {total_k/len(loader):.4f}")

    # 保存模型
    torch.save(model.state_dict(), "cdrh3_cvae_v1.pth")
    print("\n训练完成！模型权重已保存为 cdrh3_cvae_v1.pth")

if __name__ == "__main__":
    train()