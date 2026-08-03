from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "01_reproducible_experiments.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


notebook = nbf.v4.new_notebook()
notebook["metadata"]["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
notebook["metadata"]["language_info"] = {"name": "python", "version": "3.12"}
notebook["cells"] = [
    markdown(
        """# 去中心化学习与拜占庭鲁棒性：可复现实验

本 Notebook 是高校考核的可执行实验记录。它不隐藏训练过程，而是读取由固定配置生成的逐轮结果，检查实验完整性，并复算核心结论。

## tl;dr

- 五个随机种子下，D-PSGD 与 SGP 在正常条件下达到与集中式 SGD 接近的测试性能。
- 两个拜占庭节点的模型替换攻击使普通 D-PSGD 发散并接近随机预测。
- 坐标中位数防御恢复可学习性，但存在可量化的准确率代价。
- 恶意比例与异质性消融揭示防御边界；真实数据 5 种子复核达到约 97% 准确率。

具体数值由下方执行结果自动生成。"""
    ),
    markdown(
        r"""## Context & Methods

### Key Assumptions

1. 八个节点共享同一条件分布 $P(y\mid x)$，但节点特征分布存在协变量偏移，用于模拟非 IID。
2. 正常 D-PSGD 使用双随机矩阵；SGP 使用列随机有向矩阵与 Push-Sum 权重校正。
3. 攻击者可发送任意模型，本实验采用放大符号翻转的模型替换攻击。
4. 防御为逐坐标中位数；它是实验性基线，不宣称覆盖所有攻击或稀疏图威胁模型。"""
    ),
    code(
        """from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / 'artifacts').exists():
    ROOT = ROOT.parent

config = json.loads((ROOT / 'configs' / 'main.json').read_text(encoding='utf-8'))
curves = pd.read_csv(ROOT / 'artifacts' / 'results' / 'curves.csv')
summary = pd.read_csv(ROOT / 'artifacts' / 'results' / 'summary.csv')
print(f"Rows: {len(curves):,}; seeds: {sorted(curves.seed.unique())}; algorithms: {curves.algorithm.nunique()}")
assert curves.seed.nunique() == len(config['seeds'])
assert curves.algorithm.nunique() == 7
assert not curves[['test_loss', 'test_accuracy']].isna().any().any()
display(summary.round(4))"""
    ),
    markdown("## Data\n\n数据由 `src/dml_security/data.py` 确定性生成。下面检查每种算法是否具有相同的随机种子和评估轮次，避免不公平比较。"),
    code(
        """coverage = curves.groupby('algorithm').agg(
    seeds=('seed', 'nunique'),
    evaluations=('iteration', 'count'),
    first_iteration=('iteration', 'min'),
    last_iteration=('iteration', 'max'),
)
display(coverage)
assert (coverage['seeds'] == len(config['seeds'])).all()
assert (coverage['first_iteration'] == 0).all()
assert (coverage['last_iteration'] == config['iterations']).all()"""
    ),
    markdown("## Results\n\n### 1. 正常条件下的收敛"),
    code("display(Image(filename=str(ROOT / 'artifacts' / 'figures' / 'convergence_loss.png')))") ,
    markdown("### 2. 拜占庭攻击与鲁棒防御"),
    code("display(Image(filename=str(ROOT / 'artifacts' / 'figures' / 'security_accuracy.png')))") ,
    code(
        """indexed = summary.set_index('algorithm')
clean = indexed.loc['D-PSGD (complete)']
attacked = indexed.loc['D-PSGD + Byzantine']
robust = indexed.loc['Robust D-PSGD + Byzantine']

recovery_points = 100 * (robust.test_accuracy_mean - attacked.test_accuracy_mean)
clean_cost_points = 100 * (clean.test_accuracy_mean - robust.test_accuracy_mean)
loss_amplification = attacked.test_loss_mean / clean.test_loss_mean

print(f"防御相对无防御攻击恢复：{recovery_points:.2f} 个百分点")
print(f"防御相对干净训练代价：{clean_cost_points:.2f} 个百分点")
print(f"攻击造成的最终损失放大倍数：{loss_amplification:.3e}")
assert recovery_points > 10
assert clean_cost_points < 8
assert loss_amplification > 1e6"""
    ),
    markdown("### 3. 拓扑、谱间隙与通信结构"),
    code(
        """topology_rows = summary[summary.algorithm.str.startswith('D-PSGD (')].copy()
topology_rows['accuracy_percent'] = 100 * topology_rows['test_accuracy_mean']
display(topology_rows[['algorithm', 'spectral_gap', 'consensus_error_mean', 'accuracy_percent']].round(5))"""
    ),
    markdown("### 4. 异质性与拜占庭比例消融"),
    code(
        """heterogeneity = pd.read_csv(ROOT / 'artifacts' / 'results' / 'heterogeneity_ablation.csv')
attacks = pd.read_csv(ROOT / 'artifacts' / 'results' / 'byzantine_ablation.csv')
display(Image(filename=str(ROOT / 'artifacts' / 'figures' / 'heterogeneity_ablation.png')))
display(Image(filename=str(ROOT / 'artifacts' / 'figures' / 'byzantine_ablation.png')))

clean_ablation = attacks[attacks.n_byzantine == 0].groupby('algorithm').test_accuracy.mean()
attack_25 = attacks[attacks.n_byzantine == 2].groupby('algorithm').test_accuracy.mean()
clean_defense_cost = 100 * (clean_ablation['Mean aggregation'] - clean_ablation['Coordinate median'])
recovery_25 = 100 * (attack_25['Coordinate median'] - attack_25['Mean aggregation'])
print(f'中位数的干净精度代价：{clean_defense_cost:.2f} 个百分点')
print(f'25% 攻击比例下的恢复：{recovery_25:.2f} 个百分点')
assert 1.0 < clean_defense_cost < 5.0
assert recovery_25 > 10.0"""
    ),
    markdown("### 5. 真实数据外部有效性复核"),
    code(
        """real_summary = pd.read_csv(ROOT / 'artifacts' / 'results' / 'real_data_summary.csv')
display(real_summary[['algorithm', 'test_accuracy_mean', 'test_accuracy_std']].round(4))
display(Image(filename=str(ROOT / 'artifacts' / 'figures' / 'real_data_accuracy.png')))
assert real_summary.seeds.eq(5).all()
assert real_summary.test_accuracy_mean.min() > 0.95"""
    ),
    markdown(
        """## Takeaways

1. **算法复现有效**：正常条件下两类去中心化算法均稳定下降，结果与集中式参考接近。
2. **共识不是安全性**：双随机平均能在诚实条件下达成共识，但任意消息攻击会破坏有界扰动假设。
3. **鲁棒性有代价**：中位数聚合阻止极端模型主导更新，却对非 IID 的诚实差异也产生压缩，因此恢复性能低于干净训练。
4. **外部有效性增强**：真实二分类数据上的表现接近集中式参考，但仍不能替代非凸深度模型验证。
5. **结论边界明确**：隐蔽攻击、后门、差分隐私和稀疏局部邻域仍需进一步验证。"""
    ),
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(OUTPUT)
