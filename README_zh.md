<h1 align="center">Unlimited-SVG2Real: Path-Conditioned Flow Matching for Photo Synthesis</h1>

<p align="center">
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/lang-English-lightgrey"></a>
  <a href="README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/lang-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-blue"></a>
  &nbsp;
  <a href="assets/Unlimited-SVG2Real.pdf"><img alt="Paper PDF" src="https://img.shields.io/badge/paper-PDF-b31b1b"></a>
  <a href="https://huggingface.co/gulucaptain/Unlimited-SVG2Image"><img alt="Hugging Face · gulucaptain/Unlimited-SVG2Image" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-gulucaptain%2FUnlimited--SVG2Image-yellow"></a>
</p>

<p align="center"><b>从 SVG 生成照片，保留画面构图。</b><br>
用可见路径约束形状与遮挡，用可选的场景描述引导材质与光照。</p>

<p align="center"><a href="assets/hero-row.png"><img src="assets/hero-row.png" width="840" alt="SVG and generated photograph pairs: macaws, mountain stream, snowy cabin"></a></p>

<p align="center"><a href="assets/hero-row-sparse.png"><img src="assets/hero-row-sparse.png" width="840" alt="Eight-color SVG and generated photograph pairs: coastal lighthouse, propeller aircraft, window with flowers"></a></p>

<p align="center"><a href="assets/hero-row-captioned.png"><img src="assets/hero-row-captioned.png" width="840" alt="SVG and caption-guided photograph pairs: living room, fruit still life, city skyline at night"></a></p>

<p align="center"><sub>每组左侧为输入 SVG，右侧为模型生成结果。鹦鹉和溪流使用八色描图，小屋使用额外的场景描述。 查看 <a href="assets/">512 设置下的案例</a>。</sub></p>

## 从矢量图生成照片

- **路径引导**。模型读取每条可见路径的颜色、面积、绘制顺序和边界，在色块内补全纹理。
- **抽象程度控制**。可选择原始描图、剪枝描图、合并色块或稀疏轮廓四种输入表示。
- **文字引导**。固定同一幅 SVG，添加场景描述即可探索不同的材质和光照。

## 快速开始

在支持 BF16 的 NVIDIA GPU 和 Linux 环境下，从仓库根目录执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 提前下载 FLUX.2 权重

推理前，先缓存 [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) 的流水线组件和 [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) 的 Transformer。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "black-forest-labs/FLUX.2-klein-4B",
    allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "vae/*"],
)
snapshot_download("black-forest-labs/FLUX.2-klein-base-4B", allow_patterns="transformer/*")
PY
```

Diffusers 从 Hugging Face Hub 缓存读取这些文件，通常位于 `~/.cache/huggingface/hub`。如通过 `HF_HUB_CACHE` 指定目录，下载和推理时使用同一个值。

### 运行推理

CLI 会优先读取本地的 `models/unlimited-svg2real.pt`，否则在首次运行时从 Hugging Face 下载 [Unlimited-SVG2Real 项目权重](https://huggingface.co/gulucaptain/Unlimited-SVG2Image)。也可用 `--checkpoint` 指定项目权重路径。详情见[模型说明](models/README.md)。

```bash
python -m svg2real.infer examples/snowy_cabin_flat.svg \
  --level pruned-trace --seed 0 \
  --caption "a wooden cabin in the snow at dusk with warm lit windows and pine trees" \
  --output outputs/cabin.png
```

## 选择输入的抽象程度

`--level` 选择模型使用的抽象级别嵌入。四个取值为原始描图 `original-trace`、剪枝描图 `pruned-trace`、合并色块 `merged-regions` 和稀疏轮廓 `sparse-silhouettes`。这些参数不会修改源 SVG。省略 `--caption` 时使用固定的照片生成指令。输出选择最接近输入宽高比的训练分桶，总像素数约为 512²。

## 工作原理

冻结的 VAE 编码 SVG 渲染图。路径编码器将区域特征、边界和图层顺序投影到同一网格，两者相加，作为流匹配模型的参考条件。

对平面插画，描述材质、时间和光照通常比重复画面布局更有帮助。照片描图中的大轮廓较容易保留，小脸、文字和细线可能失真。共享 H200 上的 24 次复杂场景测试中，单图推理中位数为 7.2 秒，峰值显存分配量为 16.3 GiB。

## 使用自己的配对数据训练

准备坐标对齐的同名 JPG 和 SVG，可附同名 TXT 图像描述。安装额外依赖后，以下命令会生成三种简化图、按原照片划分数据集，并训练路径条件生成模型。

```bash
pip install -r requirements-train.txt
export SVG2REAL_DATA="$PWD/data"
python -m svg2real.prepare /path/to/aligned-pairs
torchrun --nproc_per_node=4 -m svg2real.train --out runs/path-conditioned \
  --batch 48 --res 512 --steps 3000 --lr 2e-4 --lr-new 5e-4 --keep-every 3000
```

每卡批量和梯度累积步数可按显存调整。训练支持从 `last.pt` 续训。导出推理权重的方法见[模型说明](models/README.md)。

## 引用

```bibtex
@misc{unlimitedsvg2real2026,
  title  = {Unlimited-SVG2Real: Path-Conditioned Flow Matching for Photo Synthesis},
  author = {{Unlimited-SVG2Real Team}},
  year   = {2026}
}
```
