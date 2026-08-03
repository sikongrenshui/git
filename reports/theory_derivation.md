# 核心理论精读：分布式次梯度方法的收敛机制

## 1. 选文与选择理由

精读论文：A. Nedić and A. Ozdaglar, *Distributed Subgradient Methods for Multi-Agent Optimization*, IEEE Transactions on Automatic Control, 54(1):48–61, 2009。作者公开版本：<https://web.mit.edu/asuman/Desktop/asuman/www/documents/distributed-journal-final.pdf>。

选择这篇论文不是因为它最新，而是因为它奠定了“局部下降 + 邻居混合”的证明模板。D-PSGD、去中心化联邦学习和许多鲁棒扩展仍可拆成两个相同问题：

1. 网络混合能否压低节点间分歧？
2. 在分歧尚未消失时，平均状态是否仍朝全局最优点下降？

本文完整推导论文固定步长情形的 Proposition 3，并说明如何由其得到典型的 (O(k^{-1/2})) 有限时间界。

## 2. 问题、符号与算法

网络中有 (m) 个智能体。第 (i) 个智能体只知道凸函数 (f_i:\mathbb{R}^d\to\mathbb{R})，全局目标为

\[
\min_{x\in\mathbb{R}^d} f(x),\qquad f(x)=\sum_{i=1}^m f_i(x).
\]

节点 (i) 在第 (k) 轮持有 (x_i(k))，利用混合矩阵 (A(k)=[a_{ij}(k)]) 接收邻居状态，并执行

\[
x_i(k+1)=\sum_{j=1}^m a_{ij}(k)x_j(k)-\alpha d_i(k),
\qquad d_i(k)\in\partial f_i(x_i(k)).
\tag{1}
\]

矩阵形式为

\[
X(k+1)=A(k)X(k)-\alpha D(k).
\tag{2}
\]

这里的两项职责不同：(A(k)X(k)) 负责共识，(-\alpha D(k)) 负责优化。证明的核心正是控制二者的耦合误差。

## 3. 技术条件及不可替代性

### 3.1 图与通信条件

- **联合连通性**：跨一个有界时间窗的通信图必须能传播所有节点的信息；否则网络可能永久分裂，各连通分量只优化自己的局部目标。
- **有界通信间隔**：任一必要边不能无限期消失；它把“最终会通信”强化为可用于有限时间界的条件。
- **双随机权重**：(A(k)\mathbf 1=\mathbf 1) 且 \(\mathbf 1^T A(k)=\mathbf 1^T\)。行随机保证每个节点做凸组合，列随机保证全网平均值不被混合步骤改变。
- **正权重下界**：非零权重至少为 (eta>0)，排除信息传播权重无限趋近于零的退化情况。

### 3.2 优化条件

- 每个 (f_i) 为凸函数；
- 存在统一的次梯度上界 (|d_i(k)|\le L)；
- 最优解集合 (X^*\neq\varnothing)；
- 固定步长 (alpha>0)。

固定步长不会保证精确收敛到最优值，而是得到“先以 (1/k) 衰减、最终停在 (O(\alpha)) 邻域”的结论。这不是证明松弛，而是恒定噪声/扰动下的结构性误差地板。

## 4. 证明依赖图

\[
\text{联合连通 + 权重下界}
\Rightarrow
\text{矩阵乘积几何混合}
\Rightarrow
\text{节点分歧有界}
\Rightarrow
\text{平均状态近似次梯度下降}
\Rightarrow
\text{望远镜求和 + 凸性}
\Rightarrow
\text{平均迭代的目标函数界}.
\]

## 5. 第一步：平均状态的精确递推

定义网络平均值

\[
y(k)=\frac1m\sum_{i=1}^m x_i(k).
\tag{3}
\]

对式（1）求和。双随机性的列和条件给出

\[
\begin{aligned}
y(k+1)
&=\frac1m\sum_i\sum_j a_{ij}(k)x_j(k)-\frac{\alpha}{m}\sum_i d_i(k)\\
&=\frac1m\sum_j\left(\sum_i a_{ij}(k)\right)x_j(k)-\frac{\alpha}{m}\sum_i d_i(k)\\
&=y(k)-\frac{\alpha}{m}\sum_i d_i(k).
\end{aligned}
\tag{4}
\]

重要理解：平均状态并非严格对 (f) 做次梯度下降，因为 (d_i(k)) 取在不同的 (x_i(k))，而不是共同的 (y(k))。因此下一步必须把这种“不同点取梯度”的偏差变成共识误差。

## 6. 第二步：矩阵乘积带来几何混合

定义状态转移矩阵

\[
\Phi(k,s)=A(k)A(k-1)\cdots A(s).
\tag{5}
\]

在联合连通、有界通信间隔和权重下界下，存在常数 (q\in(0,1)) 与 (C_\Phi>0)，使

\[
\left|[\Phi(k,s)]_{ij}-\frac1m\right|
\le C_\Phi q^{k-s}.
\tag{6}
\]

论文给出了由 (eta)、节点数 (m) 和通信窗 (B) 构成的显式常数；其机制可分为三步：

1. 在长度至多 (B_0=(m-1)B) 的窗口内，生成树上的信息能到达所有节点；
2. 每条有效路径的乘积权重至少为 (eta^{B_0})；
3. 每经过一个窗口，矩阵行之间的最大差异至少按固定比例收缩，重复窗口即得到几何率。

这也是实验中“谱间隙越大，共识通常越快”的理论来源。固定拓扑下，(q) 可由第二大特征值/奇异值刻画。

## 7. 第三步：把优化项视为有界扰动

展开式（2）：

\[
X(k)=\Phi(k-1,0)X(0)-\alpha\sum_{s=0}^{k-1}\Phi(k-1,s+1)D(s).
\tag{7}
\]

用式（6）减去全网平均，并利用 (|d_i(s)|\le L)，可得

\[
\|x_i(k)-y(k)\|
\le C_\Phi q^k\sum_j\|x_j(0)\|
+\alpha m L C_\Phi\sum_{r=0}^{k-1}q^r.
\tag{8}
\]

几何级数满足 (sum_{r=0}^{k-1}q^r\le(1-q)^{-1})，因此存在由网络决定的 (C_1)，使

\[
\|x_i(k)-y(k)\|\le 2\alpha L C_1.
\tag{9}
\]

解释：混合不断消除旧分歧，但每轮局部次梯度又注入 (O(\alpha L)) 的新分歧；固定步长下二者平衡为 (O(\alpha/(1-q)))。

## 8. 第四步：平均状态的下降不等式

任取 (x^*\in X^*)。由式（4）展开平方：

\[
\begin{aligned}
\|y(k+1)-x^*\|^2
&=\|y(k)-x^*\|^2
-\frac{2\alpha}{m}\sum_i d_i(k)^T(y(k)-x^*)\\
&\quad+\frac{\alpha^2}{m^2}\left\|\sum_i d_i(k)\right\|^2.
\end{aligned}
\tag{10}
\]

由次梯度不等式

\[
d_i(k)^T(x_i(k)-x^*)\ge f_i(x_i(k))-f_i(x^*).
\tag{11}
\]

再写成

\[
d_i(k)^T(y(k)-x^*)
=d_i(k)^T(x_i(k)-x^*)+d_i(k)^T(y(k)-x_i(k)).
\tag{12}
\]

利用 Cauchy–Schwarz、次梯度有界性，以及有界次梯度蕴含的 Lipschitz 性，得到

\[
\sum_i d_i(k)^T(y(k)-x^*)
\ge f(y(k))-f^*-2L\sum_i\|x_i(k)-y(k)\|.
\tag{13}
\]

同时

\[
\left\|\sum_i d_i(k)\right\|^2\le m^2L^2.
\tag{14}
\]

将式（9）、（13）、（14）代入式（10），整理为

\[
\frac{2\alpha}{m}\bigl(f(y(k))-f^*\bigr)
\le \|y(k)-x^*\|^2-\|y(k+1)-x^*\|^2
+\alpha^2L^2C,
\tag{15}
\]

其中 (C=1+8mC_1)。第一项是可望远镜相消的势函数下降，第二项汇总随机/局部更新规模与网络分歧。

## 9. 第五步：望远镜求和与时间平均

对 (k=0,\ldots,K-1) 求和：

\[
\frac{2\alpha}{m}\sum_{k=0}^{K-1}\bigl(f(y(k))-f^*\bigr)
\le \operatorname{dist}^2(y(0),X^*)+K\alpha^2L^2C.
\tag{16}
\]

定义遍历平均

\[
\hat y(K)=\frac1K\sum_{k=0}^{K-1}y(k).
\tag{17}
\]

由凸性与 Jensen 不等式

\[
f(\hat y(K))\le\frac1K\sum_{k=0}^{K-1}f(y(k)).
\tag{18}
\]

最终得到 Proposition 3 的核心结论

\[
\boxed{
f(\hat y(K))-f^*
\le
\frac{m\operatorname{dist}^2(y(0),X^*)}{2\alpha K}
+\frac{\alpha L^2C}{2}
}.
\tag{19}
\]

第一项是有限迭代误差，随 (K) 衰减；第二项是固定步长误差地板，随 (alpha) 增大。

## 10. 步长最优化与 (O(K^{-1/2})) 率

将右侧写成 (A/(\alpha K)+B\alpha)，其中

\[
A=\frac{m\operatorname{dist}^2(y(0),X^*)}{2},\qquad B=\frac{L^2C}{2}.
\]

对 (alpha) 求导并令其为零：

\[
-\frac{A}{\alpha^2K}+B=0
\quad\Rightarrow\quad
\alpha^*=\sqrt{\frac{A}{BK}}.
\tag{20}
\]

代回得

\[
f(\hat y(K))-f^*\le 2\sqrt{\frac{AB}{K}}=O(K^{-1/2}).
\tag{21}
\]

这里使用了“已知训练预算 (K) 的常步长”。若要生成单条无限序列并精确收敛，通常改用满足 (sum_k\alpha_k=\infty)、(sum_k\alpha_k^2<\infty) 的递减步长。

## 11. 技术贡献与边界

### 贡献

- 把时变网络上的共识误差显式带入优化误差；
- 给出通信窗口、权重下界与收敛常数的连接；
- 建立后来 D-PSGD 中常见的“优化误差 + 网络误差”分析结构。

### 边界

- 凸、次梯度有界，与现代深度网络的非凸设置不同；
- 依赖双随机矩阵，不能直接处理一般有向图；SGP 使用 Push-Sum 权重校正解决这一点；
- 假设节点诚实，没有拜占庭攻击；恶意消息会破坏凸组合和有界扰动假设；
- 有界次梯度在无约束深度模型上偏强；
- 理论主要刻画迭代复杂度，不等同于真实墙钟时间和通信延迟。

## 12. 与本项目实验的逐项对应

| 理论对象 | 实验量 |
|---|---|
| 混合矩阵 (A) | ring、exponential、complete、directed push matrix |
| 混合速度 (q) | `spectral_gap` |
| 节点分歧 (|x_i-y|) | `consensus_error` |
| 全局目标 (f(y)) | `test_loss` |
| 双随机限制 | D-PSGD 只用于无向矩阵 |
| 有向图修正 | SGP 的 numerator/weight 比值 |
| 假设被攻击破坏 | 模型替换攻击导致损失发散 |
| 鲁棒替代 | 坐标中位数聚合恢复有界训练，但引入偏差 |

## 13. 答辩时应能回答的问题

1. 为什么只有行随机不够？因为网络平均值会被平稳分布重新加权，优化的可能不是等权目标。
2. 为什么要输出时间平均？非光滑凸优化的最后迭代未必具有同样易证的函数值界，Jensen 不等式直接控制遍历平均。
3. 谱间隙和学习率是什么关系？混合越慢，分歧常数越大，需要更小步长或更多 gossip 步。
4. 为什么固定步长有误差地板？每轮局部梯度持续把节点从共识子空间拉开。
5. 拜占庭攻击破坏哪一步？它首先破坏有界扰动；若任意消息可无限放大，式（8）后的几何级数不再控制分歧。

