# AGENTS.md — AI 编程助手环境配置与开发指引

当用户要求你克隆、部署或运行本仓库（`pdf-toc-local`）时，请按以下规则自动适配本机硬件环境。**本项目必须使用 GPU 版 `paddlepaddle-gpu`，严禁在有 NVIDIA 显卡的机器上安装 CPU 版 `paddlepaddle`（CPU 版速度极慢，基本无法实际使用）**：

## 1. 自动检测显卡与选择 PaddlePaddle 版本

在安装 `paddlepaddle` / `paddlepaddle-gpu` 之前，**必须先执行 `nvidia-smi`** 检查本机是否存在 NVIDIA GPU、显卡型号以及驱动支持的最高 `CUDA Version`：

| 本机硬件 / `nvidia-smi` 检测结果 | 应执行的安装命令 |
| --- | --- |
| **RTX 20 / 30 / 40 系**（或其他 NVIDIA GPU 且 `CUDA Version >= 12.6`） | `pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/` |
| **RTX 50 系（Blackwell，sm_120）**（`CUDA Version >= 12.8`） | `pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu129/` |
| **旧版 NVIDIA 驱动**（`11.8 <= CUDA Version < 12.6`） | `pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu118/` |
| **无 NVIDIA 显卡** | 不支持正常生产运行（可明确告知用户需要 NVIDIA GPU；仅开发调试单测时可装 `pip install paddlepaddle`） |

> 若上述官方源版本变动导致安装失败，请先联网查阅 PaddlePaddle 官网最新对应 CUDA 版本的 pip 安装索引，再为当前 Python 版本选择兼容的 `paddlepaddle-gpu` wheel。

## 2. 安装后自检

安装完成后，请运行以下命令确认 GPU 已正确启用（有 N 卡时应返回 `True` 且 GPU 数量 > 0）：

```bash
python -c "import paddle; print('cuda:', paddle.device.is_compiled_with_cuda(), 'gpus:', paddle.device.cuda.device_count())"
```

并运行单元测试确认环境无异常：

```bash
python -m unittest discover -s tests -v
```

## 3. 配置与安全规范

* 从 `llm.example.json` 复制生成 `llm.json` 并提示用户填入 API Key。
* **严禁将 `llm.json`、真实 API Key、测试 PDF 或 `.work_*` 目录提交到 Git。**
* 无桌面环境或 SSH 远程测试时，使用内置 CLI 模式：`python -m pdf_toc_local -i <pdf_or_dir> -o <out_dir> -c llm.json`。
