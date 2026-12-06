# ModeSetGNN: Infrared Vibrational Mode Prediction and Molecular Candidate Ranking

本项目是复旦大学 2026 - 2027 学年秋季学期课程 “人工智能在化学中的应用”的期末项目。

本项目使用 ModeSetGNN 从分子图预测理论红外振动模式。输入一份波数和强度列表以及已有候选 SMILES 后，程序为候选生成三维构象、预测振动模式，再通过一对一匹配给候选排序。

## 快速推理

建议使用 Python 3.10–3.12。以下命令从仓库根目录运行。

```bash
python -m pip install -r requirements.txt
```

### 运行推理示例

仓库包含 99k 模型的代表权重 [`model_seed43.pt`](release-assets/model_seed43.pt)。安装依赖后，在仓库根目录运行以下命令，对示例候选分子进行排序：

```bash
python -m src.predict_cli \
  --modes examples/example_query_modes.csv \
  --candidates examples/example_candidates.txt \
  --checkpoint release-assets/model_seed43.pt \
  --out outputs/example
```

排序结果保存在 `outputs/example/`，包括 `ranking.csv` 和 `ranking.json`。

- 模式输入为 CSV，列名为 `wavenumber,intensity`，每行一个模式。波数单位为 cm⁻¹。程序保留零强度、重复频率和负波数。
- 候选文本每行一个 SMILES。程序从 SMILES 用 RDKit 生成构象，提取原子类型、键类型和键长。候选可包含 H、C、N、O、F。
- 程序默认使用 30 cm⁻¹ 的波数容差。查询有非零强度时，排序强度权重默认为 0.15。可用 `--elements C,O --element-filter exact` 限制重元素集合，另支持 `allowed` 和 `contains`。
- 输出 `ranking.csv` 和 `ranking.json`。几何或结构检查失败的候选在 CSV 中记录原因。示例用于检查运行流程，排序分数表示当前匹配规则下的相似度。

```bash
python -m pytest -q
```

## 数据和模型

代表模型以 99,020 条训练记录训练，采用 128 维原子表示、两轮消息传递和 128 个模式输出位置。种子为 43，使用第 73 轮验证表现最好的权重。

数据来源为 [SQuIRL 官方数据](https://doi.org/10.6084/m9.figshare.30734843)。原训练使用项目整理的 `SQuIRL_date_full.xlsx`，包含 133,883 条记录，其中 123,781 条通过质检。按规范化异构 SMILES 分组得到 99,020 条训练、12,380 条验证与 12,381 条测试记录。按 Excel 行号复核时，应使用与交付清单匹配的工作簿版本，SHA-256 为 `77883a382156b1083a9e8b40d0cf5e47f24efd08793a14676630dfa6c010c178`。官方数据的格式或记录顺序可能与整理版不同。整理版和原始转换步骤需向项目组获取。

| 结果 | 评估条件 |
|---|---|
| 模式匹配微平均 F1 85.01% | 种子 43，12,381 条理论测试记录，30 cm⁻¹ 容差 |
| 结构检索 Top-1 / Top-5 / Top-10 为 13.4% / 32.0% / 41.2% | 1,000 条理论查询，12,370 个初始候选。真实结构在库，准确重元素信息取自参考结构，筛选后候选平均约 4,729 个 |

评估数据见 `reports/`。检索依赖候选库覆盖，现有结果来自理论振动模式，实验红外谱的识别性能需要另行验证。

## 目录

- `src/` 包含模型、预处理、推理、训练与评估源码，以 99k 交付包为基准。
- `configs/` 和 `tests/` 来自项目开发目录。配置是开发样例，99k 已完成训练的记录见 `reports/training_summary.json`，原运行环境见 `environment.json`。
- `examples/` 包含最小推理示例。
