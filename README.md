# GeoHarness 实验包 · CVPR v3

本包可独立复核论文中的形式化求解、视觉问答和消融实验。数据、模型输出、隐藏特征及训练好的轻量分类头已包含在内。主干模型为本地 Qwen3.5-4B。无需下载论文包即可运行。

## 1. 用已有输出复核论文

在 Linux 或 WSL 下进入解压后的目录，使用 Python 3.10。安装依赖后可在 CPU 离线复核，不需要模型权重、GPU、云端服务或 LaTeX。建议将解压目录放在可写的父目录中。

~~~bash
sha256sum --quiet -c SHA256SUMS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export QWEN_ROOT="$PWD/local-models"
bash reproduce.sh cached
bash replay_visual.sh
~~~

第一条复核脚本在上一级创建 qwen-cached-* 目录，重算六个文件并逐字节比较，覆盖预测、评分、配对区间、证书验证、工具组合和点名置换。第二条在临时目录创建独立副本，重算七个视觉结果文件并比对，另外生成全部七张图及两份表格片段。脚本会打印输出目录。两条脚本均保留原始结果。

## 2. 文件与论文的对应关系

| 内容 | 入口和结果 |
| --- | --- |
| 符号求解与证明 | src/geometry.py、linear.py、search.py、agent.py |
| 策略训练 | src/context.py、train.py、fit_canonical.py 和 weights/ |
| 形式化实验 | results/metrics.json、predictions.jsonl、scores.csv、audit.json |
| 工具组合与点名置换 | results/budget.json、stability.json 和 src 下的同名脚本 |
| 图像与题干 | cvpr/experiments/images/ 和 manifest.json，含 2,410 道测试题 |
| 原图、仅题干、替换图及解析 | cvpr/experiments/raw/ 下的 9,640 条生成记录 |
| 视觉实验与消融 | cvpr/experiments/ 下的 direct.json、metrics.json、layout.json、visual_scores.csv、per_item.jsonl |
| 绘图 | cvpr/figures.py 和 cvpr/visual_figures.py，由 replay_visual.sh 调用 |
| 数据来源和预先设定的方案 | data/SOURCE.md、idea-stage/、refine-logs/、cvpr/experiments/PLAN.md |

原始 128 题试验单独保存在 data/vision.json 和 results/ 中。全量视觉实验与形式化测试使用同一批 2,410 题。图像匹配开发集的情况见 cvpr/experiments/overlap.json。模型的数值补答不带符号证书。探索性分析范围见 cvpr/AUDIT.md。

## 3. 可选的重新推理和训练

本包不含 Qwen 主干权重或上游完整 Parquet。所用提取数据已包含。权重版本和文件信息见 data/checkpoint.json。自行配置 GPU 环境时使用单独的虚拟环境。参考配置为 PyTorch 2.11.0、CUDA 13、Transformers 5.6.2、vLLM 0.20.0、Accelerate 1.15.0、NumPy 2.3.5。将 QWEN_PATH 指向本地权重目录。模型按离线模式加载。

~~~bash
export QWEN_PATH=/path/to/Qwen3.5-4B
bash aris-geo 41 --proof-only
bash reproduce.sh fresh
~~~

fresh 运行形式化实验及原 128 题试验，分片生成使用 0 至 3 号 GPU。全量视觉实验由 bash cvpr/experiments/run.sh 单独运行，使用 0 至 7 号 GPU，自动跳过已有输出。若需重新生成，请在独立副本中先将 cvpr/experiments/raw 改名备份。对新输出评分时，在副本根目录运行下列命令。缓存复核脚本中的逐字节比对专供原缓存使用。

~~~bash
mkdir -p cvpr/tables
for step in count_control direct measure analyze layout; do
    python "cvpr/experiments/$step.py" || exit 1
done
~~~

若需要从上游重新提取图像，请参考 data/SOURCE.md，安装 pyarrow 并设置 FORMALGEO 为原始 Parquet 的绝对路径。原研究用 ARIS 管理研究状态，缓存复核可独立执行。
