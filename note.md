# 用于二分类任务的多层感知机，从模型定义到反向传播的完整推导

### 网络结构
- 输入层: 2个神经元
- 隐藏层: 3个神经元
- 输出层: 1个神经元

### 参数定义
- 样本数: m
- 特征矩阵: $\mathbf{X} \in \mathbb{R}^{m \times 2}$
- 标签矩阵: $\mathbf{Y} \in \mathbb{R}^{m \times 1}$
- 输入层到隐藏层: 
    - 权重矩阵: $\mathbf{W}^{(1)} \in \mathbb{R}^{2 \times 3}$
    - 偏置向量: $\mathbf{b}^{(1)} \in \mathbb{R}^{1 \times 3}$
- 隐藏层到输出层: 
    - 权重向量: $\mathbf{W}^{(2)} \in \mathbb{R}^{3 \times 1}$
    - 偏置标量: $\mathbf{b}^{(2)} \in \mathbb{R}$

### 激活函数
- ReLU:
$$
\text{ReLU}(z) = \max(0, z) = 
\begin{cases} 
z & \text{if } z > 0 \\
0 & \text{if } z \leq 0 
\end{cases}
$$

$$
\text{ReLU}'(z) = 
\begin{cases} 
1 & \text{if } z > 0 \\
0 & \text{if } z \leq 0 
\end{cases}
$$
- Sigmoid: 
$$
\text{Sigmoid}(z)=\frac{1}{1 + e^{-z}}
$$
$$
\text{Sigmoid}'(z) = \text{Sigmoid}(z)(1 - \text{Sigmoid}(z))
$$

### 前向传播
$$
\mathbf{Z}^{(1)}=\mathbf{X}\mathbf{W}^{(1)}+\mathbf{b}^{(1)} \in \mathbb{R}^{m \times 3}, \quad \mathbf{A}^{(1)}=\text{ReLU}(\mathbf{Z}^{(1)}) \in \mathbb{R}^{m \times 3}
$$
$$
\mathbf{Z}^{(2)}=\mathbf{A}^{(1)}\mathbf{W}^{(2)}+\mathbf{b}^{(2)}  \in \mathbb{R}^{m \times 1}, \quad \mathbf{\hat{Y}}=\text{Sigmoid}(\mathbf{Z}^{(2)}) \in \mathbb{R}^{m \times 1}
$$

### 损失函数(二元交叉熵, Binary Cross Entropy)
$$
L = -\frac{1}{m} \sum_{i=1}^m \left[ y^{(i)} \log \hat{y}^{(i)} + (1 - y^{(i)}) \log (1 - \hat{y}^{(i)}) \right]
$$

### 反向传播
- 输出层梯度: 
$$
\frac{\partial L}{\partial \mathbf{Z}^{(2)}}=\frac{\partial L}{\partial \mathbf{\hat{Y}}} \odot \text{Sigmoid}'(\mathbf{Z}^{(2)})=\frac{\mathbf{\hat{Y}}-\mathbf{Y}}{m \cdot \mathbf{\hat{Y}} \odot (1-\mathbf{\hat{Y}})} \odot (\mathbf{\hat{Y}} \odot (1-\mathbf{\hat{Y}}))=\frac{\mathbf{\hat{Y}}-\mathbf{Y}}{m} \in \mathbb{R}^{m \times 1}
$$
$$
\frac{\partial L}{\partial \mathbf{W}^{(2)}}=(\mathbf{A}^{(1)})^T \frac{\partial L}{\partial \mathbf{Z}^{(2)}} \in \mathbb{R}^{3 \times 1}
$$
$$
\frac{\partial L}{\partial \mathbf{b}^{(2)}}=\mathbf{1}_{m}^T \frac{\partial L}{\partial \mathbf{Z}^{(2)}} \in \mathbb{R}
$$
- 隐藏层梯度: 
$$
\frac{\partial L}{\partial \mathbf{A}^{(1)}}=\frac{\partial L}{\partial \mathbf{Z}^{(2)}}(\mathbf{W}^{(2)})^T \in \mathbb{R}^{m \times 3}
$$
$$
\frac{\partial L}{\partial \mathbf{Z}^{(1)}}=\frac{\partial L}{\partial \mathbf{A}^{(1)}} \odot \text{ReLU}'(\mathbf{Z}^{(1)}) \in \mathbb{R}^{m \times 3}
$$
$$
\frac{\partial L}{\partial \mathbf{W}^{(1)}}=X^T \frac{\partial L}{\partial \mathbf{Z}^{(1)}} \in \mathbb{R}^{2 \times 3}
$$
$$
\frac{\partial L}{\partial \mathbf{b}^{(1)}}=\mathbf{1}_{m}^T \frac{\partial L}{\partial \mathbf{Z}^{(1)}} \in \mathbb{R}^{1 \times 3}
$$

### 梯度下降更新
设学习率为 $\eta$: 
$$
\mathbf{W}^{(2)} := \mathbf{W}^{(2)} - \eta \cdot \frac{\partial L}{\partial \mathbf{W}^{(2)}}
$$
$$
\mathbf{b}^{(2)} := \mathbf{b}^{(2)} - \eta \cdot \frac{\partial L}{\partial \mathbf{b}^{(2)}}
$$
$$
\mathbf{W}^{(1)} := \mathbf{W}^{(1)} - \eta \cdot \frac{\partial L}{\partial \mathbf{W}^{(1)}}
$$
$$
\mathbf{b}^{(1)} := \mathbf{b}^{(1)} - \eta \cdot \frac{\partial L}{\partial \mathbf{b}^{(1)}}
$$
