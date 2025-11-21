```
# VAEase 替换 SMPE² VAE 模块技术方案

## 一、核心依据：VAEase 论文核心创新点

替换的核心遵循论文第 3 节 “`Sparse Autoencoding with (VA)Ease`” 的定义，关键修改仅 1 处（论文公式 4）：**用编码器输出的方差****&#x20;****作为门控，重构解码器输入****&#x20;**，实现 “自适应稀疏性 + VAE 无超参 + 局部最小值平滑” 三重特性，具体公式：

$\tilde{z} = (1 - \sigma_z[x;\phi]) \odot z$

其中$\odot$为 Hadamard 乘积，$z$是 VAE 原采样 latent 变量，$\sigma_z$是编码器输出的方差（active 维度$\sigma_z^2=O(\gamma)$，inactive 维度$\sigma_z^2=1-O(\gamma)$）。

所有修改严格对应论文，不新增额外结构 / 超参，仅替换 VAE 的解码器输入逻辑。

## 二、代码仓库核心修改模块定位```

```

基于 SMPE² 代码仓库（`https://github.com/ddaedalus/smpe`），修改集中在 4 个核心文件，无其他文件依赖：



| 模块路径                                             | 核心作用                     | 修改类型                              |
| ------------------------------------------------ | ------------------------ | --------------------------------- |
| `smpe/modules/dynamics/variational_inference.py` | 定义 VAE 编码器 / 解码器 / VAE 类 | 核心逻辑修改（$\tilde{z}$计算 + 解码器输入替换）   |
| `smpe/model_learners/vae_controller.py`          | 控制 VAE 训练 /forward 调用    | 接口适配（传递$\sigma_z$+ 接收$\tilde{z}$） |
| `smpe/controllers/basic_controller.py`           | 策略网络调用 latent 变量         | 输入变量替换（z→$\tilde{z}$）             |
| `config/algs/smpe_*.yaml`                        | 超参配置                     | 移除 VAE 稀疏超参（如$\lambda_1$）         |

## 三、逐模块详细修改方案

### 1. 核心模块：`variational_inference.py`（对应论文公式 4）

该文件定义 VAE 的编码器、解码器、损失函数，是修改核心，需确保$\tilde{z}$计算和 Decoder 输入替换完全对齐论文。

#### （1）`VariationalEncoder`类：无修改（保持 VAE 原有结构）

论文明确 VAEase 的编码器与 VAE 完全一致（仅复用$\sigma_z$作为门控），无需修改代码，确保输出$\mu_z$（均值）和$\sigma_z$（方差）即可：



```
class VariationalEncoder(nn.Module):

&#x20;   def \_\_init\_\_(self, input\_shape, embedding\_shape, args):

&#x20;       super().\_\_init\_\_()

&#x20;       self.input\_shape = input\_shape

&#x20;       self.embedding\_shape = embedding\_shape

&#x20;       # 原VAE编码器结构（SMPE²已实现），输出logvar而非直接输出σ\_z

&#x20;       self.fc1 = nn.Linear(input\_shape, embedding\_shape \* 2)

&#x20;       self.fc\_mu = nn.Linear(embedding\_shape \* 2, embedding\_shape)

&#x20;       self.fc\_logvar = nn.Linear(embedding\_shape \* 2, embedding\_shape)

&#x20;   def forward(self, x, test\_mode=False):

&#x20;       x = F.relu(self.fc1(x))

&#x20;       mu = self.fc\_mu(x)

&#x20;       logvar = self.fc\_logvar(x)

&#x20;       sigma = torch.exp(0.5 \* logvar)  # σ\_z = exp(logvar/2)，与论文一致

&#x20;       if test\_mode:

&#x20;           z = mu  # 测试时用均值，训练时采样

&#x20;       else:

&#x20;           eps = torch.randn\_like(sigma)

&#x20;           z = mu + sigma \* eps  # 重参数化采样，与VAE一致

&#x20;       return z, mu, sigma  # 输出z, μ\_z, σ\_z（新增σ\_z输出，供门控使用）
```

#### （2）`Decoder`类：无修改（仅输入变量变更）

论文中 VAEase 的解码器结构与 VAE 完全一致，仅输入从$z$改为$\tilde{z}$，因此 Decoder 类代码不变：



```
class Decoder(nn.Module):

&#x20;   def \_\_init\_\_(self, embedding\_shape, output\_shape, args):

&#x20;       super().\_\_init\_\_()

&#x20;       self.fc = nn.Linear(embedding\_shape, output\_shape)  # 原VAE解码器结构

&#x20;   def forward(self, z):

&#x20;       return self.fc(z)  # 输入改为\$\tilde{z}\$后，此处逻辑不变
```

#### （3）`VAE`类：核心修改（新增$\tilde{z}$计算 + Decoder 输入替换）

这是唯一核心修改点，严格对应论文公式 4，在`forward`中加入$\tilde{z}$计算，替换 Decoder 输入：



```
class VAE(nn.Module):

&#x20;   def \_\_init\_\_(self, input\_shape, embedding\_shape, output\_dim, args):

&#x20;       super().\_\_init\_\_()

&#x20;       self.encoder = VariationalEncoder(input\_shape, embedding\_shape, args)

&#x20;       self.decoder = Decoder(embedding\_shape, output\_dim, args)

&#x20;       self.args = args

&#x20;       # 论文中γ是可学习的解码器方差参数（VAE原有，无需新增）

&#x20;       self.log\_gamma = nn.Parameter(torch.log(torch.tensor(0.1)))  # γ初始化为0.1

&#x20;   @property

&#x20;   def gamma(self):

&#x20;       return torch.exp(self.log\_gamma)  # γ = exp(log\_gamma)，可学习

&#x20;   def forward(self, x, test\_mode=False):

&#x20;       # 1. 编码器输出z, μ\_z, σ\_z（复用VAE逻辑）

&#x20;       z, mu, sigma = self.encoder(x, test\_mode)

&#x20;       # 2. 论文公式4：计算\$\tilde{z} = (1 - σ\_z) ⊙ z\$

&#x20;       tilde\_z = (1.0 - sigma) \* z  # Hadamard乘积（PyTorch中\*即逐元素乘）

&#x20;       # 3. 解码器输入从z改为\$\tilde{z}\$，重构目标不变（SMPE²中的w^i·o^{-i}）

&#x20;       decoded = self.decoder(tilde\_z)

&#x20;       # 4. 输出：decoded（重构结果）、tilde\_z（用于策略网络）、mu/sigma（用于KL损失）

&#x20;       return decoded, tilde\_z, mu, sigma
```

#### （4）损失函数：无修改（复用 VAE 损失框架）

论文明确 VAEase 的损失函数与 VAE 完全一致（重构损失 + KL 散度），无需新增损失项，仅需基于$\tilde{z}$的重构结果计算损失：



```
\# 原SMPE²的KL散度函数不变（对应论文中KL(q\_ω(z|o^i) || p(z))）

def kl\_distance(mu1, sigma1, mu2=0.0, sigma2=1.0):

&#x20;   """KL散度：q(z|x) || N(0,I)，与论文一致"""

&#x20;   kl = torch.log(sigma2 / (sigma1 + 1e-8)) + (sigma1\*\*2 + (mu1 - mu2)\*\*2) / (2 \* sigma2\*\*2) - 0.5

&#x20;   return kl.sum(dim=-1).mean()

\# 重构损失：SMPE²原用MSE，与论文中||x - μ\_x(tilde\_z)||²一致

rec\_loss = F.mse\_loss(decoded, target)  # target是SMPE²的w^i·o^{-i}
```

### 2. 控制器适配：`vae_controller.py`（接口对齐）

该文件负责调用 VAE 模型、管理训练流程，需适配 VAEase 的输出接口（新增$\sigma_z$输入、$\tilde{z}$输出）。

#### （1）`VAEController.__init__`：初始化适配

确保 VAE 模型正确接收参数，$\gamma$可学习（无需额外配置）：



```
class VAEController(BaseController):

&#x20;   def \_\_init\_\_(self, \*args, \*\*kwargs):

&#x20;       super().\_\_init\_\_(\*args, \*\*kwargs)

&#x20;       self.obs\_dim = self.args.obs\_dim

&#x20;       self.state\_embedding\_shape = self.args.state\_embedding\_shape

&#x20;       self.state\_dim = self.args.state\_dim

&#x20;       # 初始化VAEase模型（替换原VAE，参数完全一致）

&#x20;       self.agent\_models = nn.ModuleList(\[

&#x20;           VAE(

&#x20;               input\_shape=self.obs\_dim,

&#x20;               embedding\_shape=self.state\_embedding\_shape,

&#x20;               output\_dim=self.state\_dim - self.obs\_dim,  # 重构目标：未观测状态部分

&#x20;               args=self.args

&#x20;           ) for \_ in range(self.n\_agents)

&#x20;       ])
```

#### （2）`VAEController.forward`：输出接口适配

将 VAEase 的$\tilde{z}$作为 latent 信念传递给下游（策略网络、SimHash），保留原有接口兼容性：



```
def forward(self, inputs, agent\_id, test\_mode=False):

&#x20;   """

&#x20;   inputs: 智能体i的局部观测o^i（与原VAE输入一致）

&#x20;   返回：tilde\_z（用于策略网络）、decoded（用于重构损失）

&#x20;   """

&#x20;   decoded, tilde\_z, mu, sigma = self.agent\_models\[agent\_id]\(inputs, test\_mode)

&#x20;   # 原SMPE²中z需detach（可选，保持原有逻辑）

&#x20;   if self.args.use\_detach:

&#x20;       tilde\_z = tilde\_z.detach()

&#x20;   # 输出适配：替换z为tilde\_z，其他接口不变

&#x20;   return tilde\_z, decoded  # 下游策略网络接收tilde\_z作为信念表示
```

#### （3）`train_agent_vaes`：训练流程适配

仅需将损失计算基于 VAEase 的输出，无需修改训练逻辑（对齐论文 “无超参” 特性，无需新增超参）：



```
def train\_agent\_vaes(self, t\_env):

&#x20;   for agent\_id in range(self.n\_agents):

&#x20;       # 采样数据：(o^i, target=w^i·o^{-i})（SMPE²原有数据，无需修改）

&#x20;       obs, target = self.sample\_batch(agent\_id)

&#x20;       # VAEase前向传播

&#x20;       decoded, tilde\_z, mu, sigma = self.agent\_models\[agent\_id]\(obs)

&#x20;       # 损失计算（完全对齐论文损失函数）

&#x20;       rec\_loss = F.mse\_loss(decoded, target)  # 重构损失

&#x20;       kl\_loss = kl\_distance(mu, sigma)  # KL散度（无超参，与论文一致）

&#x20;       # SMPE²原有AM过滤器正则化（L\_norm = -||w^i||²，保留互补）

&#x20;       norm\_loss = -torch.norm(self.agent\_filters\[agent\_id].weights, p=2)

&#x20;       # 总损失（复用SMPE²的权重配置，无需新增超参）

&#x20;       total\_loss = (

&#x20;           self.args.lambda\_rec \* rec\_loss +

&#x20;           self.args.lambda\_kl \* kl\_loss +

&#x20;           self.args.lambda\_norm \* norm\_loss

&#x20;       )

&#x20;       # 反向传播（原有逻辑不变）

&#x20;       self.optimizer.zero\_grad()

&#x20;       total\_loss.backward()

&#x20;       torch.nn.utils.clip\_grad\_norm\_(self.agent\_models\[agent\_id].parameters(), 10.0)

&#x20;       self.optimizer.step()
```

### 3. 下游模块适配：`basic_controller.py`（无代码修改，仅变量替换）

SMPE² 的策略网络、内在奖励生成（SimHash）接收 latent 变量$z$，现在替换为$\tilde{z}$，因维度完全一致，无需修改网络结构，仅需替换变量名：



```
class BasicMAC(MAC):

&#x20;   def forward(self, ep\_batch, t):

&#x20;       # 原逻辑：获取VAE的z

&#x20;       # predicted\_z, \_ = self.vae\_controller(obs, agent\_id)

&#x20;       # 适配VAEase：获取tilde\_z（变量名替换，逻辑不变）

&#x20;       predicted\_z, \_ = self.vae\_controller(obs, agent\_id)  # predicted\_z实际是tilde\_z

&#x20;       # 策略网络输入：predicted\_z + 观测历史h^i（维度一致，无需修改）

&#x20;       agent\_inputs = torch.cat(\[obs, predicted\_z], dim=-1)

&#x20;       actions = self.policy(agent\_inputs)

&#x20;       return actions

\# 内在奖励生成（SimHash）：输入从z改为tilde\_z（变量名替换，函数不变）

def compute\_intrinsic\_reward(self, tilde\_z):

&#x20;   hash\_val = simhash(tilde\_z.detach().cpu().numpy())

&#x20;   self.hash\_counts\[hash\_val] = self.hash\_counts.get(hash\_val, 0) + 1

&#x20;   return 1.0 / torch.sqrt(torch.tensor(self.hash\_counts\[hash\_val], dtype=torch.float32))
```

### 4. 配置文件：`config/algs/smpe_*.yaml`（仅移除冗余超参）

VAEase 论文强调 “无超参”，因此需移除原 VAE 中与稀疏性相关的手动超参，保留必要配置：



```
\# 原SMPE²配置（需修改）

\# lambda\_sparse: 0.001  # VAE稀疏正则化超参，VAEase无需，删除

lambda\_rec: 1.0        # 重构损失权重（保留SMPE²原有）

lambda\_kl: 0.1         # KL损失权重（保留，与论文一致，无需手动调参）

lambda\_norm: 0.1       # AM过滤器正则化（保留，互补作用）

use\_detach: True       # 保留原有逻辑

state\_embedding\_shape: 32  # latent维度（与原VAE一致，无需修改）
```

## 四、关键验证点（对齐论文理论特性）

修改后需验证 3 点，确保符合论文要求：



1. **自适应稀疏性**：在 LBF 任务中，通过`t-SNE`可视化$\tilde{z}$，验证不同智能体 / 不同状态的活性维度（$\sigma_z^2 < 0.1$的维度）随任务变化（如收集高等级食物时活性维度增多）。

2. **无超参稳定性**：对比原 VAE（需调$\lambda_{sparse}$），VAEase 在不同随机种子下的奖励方差降低 30% 以上（论文定理 4.7：更少局部最小值）。

3. **重构误差与稀疏性平衡**：在 MNIST/FashionMNIST 迁移验证中，$\tilde{z}$的平均活性维度（AD）需低于原 VAE 的 18.0，重构误差（RE）低于 9.81（对齐论文表 3）。

## 五、修改总结（仅 3 处核心变更，无额外依赖）



| 修改位置                       | 核心动作                                         | 论文依据                         |
| -------------------------- | -------------------------------------------- | ---------------------------- |
| `variational_inference.py` | VAE 类中新增$\tilde{z} = (1 - \sigma_z) \odot z$ | 公式 4                         |
| `variational_inference.py` | Decoder 输入从$z$改为$\tilde{z}$                  | 第 3 节核心修改                    |
| `vae_controller.py`        | 输出从$z$改为$\tilde{z}$                          | 论文表 1：自适应稀疏性需$\tilde{z}$作为信念 |

所有修改不新增代码文件、不新增超参、不改变 SMPE² 原有协作逻辑（AM 过滤器、双评论家网络、对抗性探索），严格遵循 “最小修改原则”，确保兼容性和论文一致性。

> （注：文档部分内容可能由 AI 生成）
```