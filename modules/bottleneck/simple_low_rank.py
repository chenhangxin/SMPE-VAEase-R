import torch
import torch.nn as nn

class SimpleLowRankLayer(nn.Module):
    """
    Minimal JiT-inspired low-rank bottleneck layer for SMPE2

    设计原则：
    1. 极简实现：只保留核心低秩分解 + 残差连接
    2. 单超参数：只有rank维度需要配置
    3. 即插即用：无需修改原有架构，直接插入过滤器输出
    """
    def __init__(self, d_in, d_out, rank):
        super().__init__()
        # 核心：低秩矩阵分解 W = A @ B
        self.A = nn.Parameter(torch.randn(d_in, rank) * (1/rank)**0.5)  # 高斯初始化
        self.B = nn.Parameter(torch.zeros(rank, d_out))  # 零初始化

        # 残差连接确保训练初期接近恒等映射
        self.residual = nn.Linear(d_in, d_out, bias=False)
        nn.init.eye_(self.residual.weight)  # 初始化为单位矩阵

    def forward(self, x):
        """
        正向传播：x -> A@B@x + 0.3 * residual(x)

        Args:
            x: 输入特征 [batch_size, d_in]

        Returns:
            输出特征 [batch_size, d_out]
        """
        # 低秩变换：x -> (x @ A) @ B
        low_rank_out = (x @ self.A) @ self.B

        # 残差连接：提供梯度捷径和稳定性
        res_out = self.residual(x)

        # 组合输出：残差权重固定0.3（无需调参）
        return low_rank_out + 0.3 * res_out

    def get_compression_ratio(self):
        """
        计算相对于全连接层的参数压缩率

        Returns:
            压缩比例（1.0表示无压缩）
        """
        d_in, d_out = self.A.shape[0], self.B.shape[1]
        rank = self.A.shape[1]

        # 原始全连接参数：d_in * d_out
        original_params = d_in * d_out
        # 低秩分解参数：d_in * rank + rank * d_out
        low_rank_params = d_in * rank + rank * d_out
        # 残差连接参数：d_in * d_out
        residual_params = d_in * d_out

        return (original_params + residual_params) / (low_rank_params + residual_params)

    def get_effective_rank(self):
        """获取当前参数矩阵的有效秩"""
        # 计算 A@B 的奇异值
        effective_matrix = self.A @ self.B
        U, S, V = torch.svd(effective_matrix)

        # 计算有效秩（奇异值大于阈值1e-6的数量）
        threshold = 1e-6
        effective_rank = (S > threshold).sum().item()
        return effective_rank