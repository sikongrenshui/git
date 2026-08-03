# 分布式学习安全基础与前沿调研

本项目完整响应赵成成老师给出的考核任务：理论精读、算法复现、性能验证与安全前沿调研。原始 Word `分布式学习安全基础与前沿调研（赵成成）.docx` 保持原样，未做任何修改。

## 核心结论

- 正常条件下，D-PSGD 与 SGP 的合成任务准确率约 64.75%–64.92%，与集中式 SGD 的 64.77% 基本一致。
- 真实 Breast Cancer Wisconsin 数据上，集中式与两类去中心化方法的 5 种子平均准确率约 97.0%–97.2%。
- 2/8 节点实施模型替换攻击时，普通平均损失升至约 `6.42e29`；坐标中位数把准确率恢复至 62.63%。
- 防御并非免费：无攻击时，坐标中位数相对均值损失约 2.40 个百分点。
- 指数图使用完全图 75% 的通信边，最终共识误差只高约 5%，体现更好的通信—共识折中。

## 一键复现

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_experiments.py --config configs\main.json
.\.venv\Scripts\python.exe scripts\run_ablations.py --config configs\ablations.json
.\.venv\Scripts\python.exe scripts\build_notebook.py
```

执行 Notebook：

```powershell
.\.venv\Scripts\python.exe -m nbconvert --execute --to notebook --inplace notebooks\01_reproducible_experiments.ipynb
```

## 交付物

- `deliverables/分布式学习安全基础与前沿调研_技术报告.docx`：15 页正式报告，含完整证明、实验、前沿和答辩问题。
- `deliverables/分布式学习安全基础与前沿调研_技术报告.pdf`：逐页渲染验收后的 PDF。
- `deliverables/分布式学习安全基础与前沿调研_答辩演示.pptx`：10 页答辩演示，含逐页来源备注。
- `notebooks/01_reproducible_experiments.ipynb`：已执行、无错误的可复现实验记录。
- `artifacts/results/`：逐轮曲线、汇总、异质性/攻击消融与真实数据结果。
- `references/papers/`：四篇核心公开论文原文；来源与 SHA-256 见 `references/README.md`。

## 目录

```text
configs/       主实验与消融配置
src/           数据、拓扑、算法、攻击、防御和评估实现
scripts/       实验、Notebook、报告构建脚本
tests/         数值正确性与端到端测试
notebooks/     已执行的实验叙事
artifacts/     原始结果、图表与 QA 证据
reports/       理论推导、前沿调研与正式报告源稿
references/    核心论文与可核验来源
deliverables/  最终 Word、PDF 和答辩演示
```

## 可复现与边界

所有随机种子、数据参数、网络拓扑、攻击比例和学习率均在 JSON 配置中显式记录。实验结论只覆盖已声明的逻辑回归、同步通信和模型替换威胁模型；项目不宣称已经实现形式化隐私，也不把坐标中位数外推为对所有隐蔽攻击或后门攻击的普遍保证。
