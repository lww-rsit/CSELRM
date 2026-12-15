# CSE-LRM 中文遥感图文检索

模型使用中文 BERT 编码原始查询、增强查询和结构化语义，通过逐维门控融合文本特征。视觉分支使用 ViT-B/16 提取图像块特征，结合网格自注意力和全局特征进行双向检索。

## 安装与验证

以下命令适用于 Windows PowerShell 和 Python 3.12，在项目根目录执行。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python scripts/smoke_test.py --output-dir runs/smoke
```

离线示例使用随机初始化的模型和四张 RSICD 图像，检查训练、续训、评估和推理。正式训练需要完整数据和预训练模型缓存，首次使用可联网下载权重。

## 数据准备

配置文件为 `configs/rsicd_cn.json`、`configs/rsitmd_cn.json` 和 `configs/ucm_captions_cn.json`。在各自的 `data` 字段指定图像根目录、标注文件和领域词表。

CSV 或 JSONL 标注需要以下字段。

```text
image_id,caption_id,split,image_path,caption_en,caption_zh,translation_status,quality_flags
```

同一图像的描述共用一个 image_id 和划分，每条描述使用唯一的 caption_id。split 取 train、val 或 test。image_path 相对于图像根目录。中文单语训练允许 caption_en 留空。正式训练和评估要求 translation_status 为 human_reviewed 且 quality_flags 为空。开发调试可添加 `--allow-unreviewed`。

可单独检查查询解析结果。

```powershell
.venv/Scripts/python scripts/inspect_query.py --query "两艘船位于仓库左侧"
```

## 训练与检索

```powershell
.venv/Scripts/python train.py --config configs/rsicd_cn.json --output-dir runs/rsicd
.venv/Scripts/python evaluate.py --config runs/rsicd/config.json --checkpoint runs/rsicd/best.pt --split test --output results/rsicd.json
.venv/Scripts/python infer.py --config runs/rsicd/config.json --checkpoint runs/rsicd/best.pt --split test --query "河流上的桥梁"
```

训练按验证集 mR 保存 best.pt。评估输出双向 R@1、R@5、R@10 和平均召回率。使用 last.pt 续训时需保持代码、数据和配置一致。

```powershell
.venv/Scripts/python train.py --config runs/rsicd/config.json --output-dir runs/rsicd --resume runs/rsicd/last.pt
```

## 消融实验

以下命令生成三个数据集的 A0 至 A8 配置和 RSITMD-CN 子模块配置。默认随机种子为 42、43、44。

```powershell
.venv/Scripts/python scripts/make_ablations.py --config configs/rsicd_cn.json --output-dir configs/ablations/rsicd
.venv/Scripts/python scripts/make_ablations.py --config configs/rsitmd_cn.json --output-dir configs/ablations/rsitmd
.venv/Scripts/python scripts/make_ablations.py --config configs/ucm_captions_cn.json --output-dir configs/ablations/ucm_captions
.venv/Scripts/python train.py --config configs/ablations/rsitmd/A8_seed42.json --output-dir runs/rsitmd_A8_seed42
```

A7 使用中文监督，A8 在训练时加入英文辅助监督。两种配置均使用中文查询进行检索。
