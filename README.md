# PDF-TOC-Local：基于本地 PaddleOCR-VL-1.8 的低成本 PDF 智能目录生成工具

面向**拥有 NVIDIA 显卡、希望把云端 API 费用压到最低**用户的批量 PDF 书签（Outline）自动识别与写入工具。

**PDF-TOC-Local** 将最耗费视觉 Token 的一阶段目录识别迁移至本地 GPU 运行的 **PaddleOCR-VL-1.8（PP-DocLayoutV4 + 1.8B 视觉语言模型）**，前端同样由本地 GPU 加速的 **PP-OCRv4** 完成页码偏移映射与目录定位，云端仅需极少量纯文本 Token 完成二阶段快速审查（单本 API 成本几乎为零），并通过**本地 GPU 线 + 后台异步 S2/落盘线**双线流水线让显卡在批处理期间保持零空转。

---

## 系列三版本导航

| 版本 | 适用设备 | 适用书籍范围 | 核心技术路线 | 特点 |
| :--- | :--- | :--- | :--- | :--- |
| **[pdf-toc-local](https://github.com/yuanmyuanmyuan/pdf-toc-local)**（本仓库） | 有 NVIDIA 显卡、追求极低 API 费 | **标准单页横排书（单册 + 多册合订本）** | 本地 GPU OCR + 本地 **PaddleOCR-VL-1.8** S1 + 异步 S2 | **省去云端视觉 Token 费**，支持多册与先缩窄目录范围 |
| **[pdf-toc-ultra](https://github.com/yuanmyuanmyuan/pdf-toc-ultra)** | 有 NVIDIA 显卡（推荐 ≥ 6GB 显存） | **标准单页横排书（单册 + 多册合订本）** | 本地 GPU OCR（版心去白边+槽位学习）+ 云端 32 切片 VLM + DeepSeek S2 | **速度最快、精度最高**，支持多册自动分册与章节抽检 |
| **[pdf-toc-cloud](https://github.com/yuanmyuanmyuan/pdf-toc-cloud)** | 轻薄本 / Mac / 无独显 | **标准单页横排单册书** | **纯云端**（零 Paddle / 零 CUDA），仅 3 个轻量依赖 | 装包几十 MB，开箱即用，多册自动拦截引导用 `ultra` |

---

## 适用范围与入口安全门禁

- **适用书籍**：标准单页**从左到右横排** PDF（适合有 NVIDIA 显卡、希望把云端视觉 Token 费用压到最低的用户），现已支持**单册**与**多册合订本**（版心去白边 + 槽位学习 + 骨架复用）。`--toc-range-mode` 默认为 `narrow`（通过 `toc_range.py` 先缩窄目录起止页再送本地 `PaddleOCR-VL-1.8`，避免非目录页拖慢本地推理）。
- **入口自动拦截（不硬扛、不卡死）**：
  - 超限页数（`> 3500` 页）或异常超大内嵌位图；
  - **竖排排版书籍**（`detect_vertical_text_pdf`）；
  - **双排宽页扫描件**（`detect_2up_spread_pdf`）；
  - **右开或物理倒序书籍**（`detect_reading_order`）；
  - **S1 目录页数 `> 32` 页**自动熔断中止。
- **输出目录结构**：成品 PDF 与失败时兜底复制的原版 PDF 均放在`<输出根目录>/<书名>.pdf`；所有过程件、报告、`toc_summary.md` 及失败原因 `error.txt` 统一放入`<输出根目录>/附件/<书名>/`。

---

## 核心特性

* **本地 PaddleOCR-VL-1.8 一阶段提取（`local_vl.py`）**：
  * 进程内单例缓存 `PaddleOCRVL(pipeline_version="v1.8")`，批处理多本书时**只冷加载一次模型**，自动禁用方向分类/展平/印章/图表等无关子模型节省显存与耗时。
  * 支持 `--stage1-backend local_vl`（默认本地省钱）与 `cloud_vlm`（可选云端视觉）一键切换。
* **双栏目录自动拆栏（`_split_two_column_if_needed`）**：
  * 纯 Pillow 毫秒级检测目录页中央纵向留白中缝；遇到双栏教材目录时自动拆分为左栏、右栏依次送入本地 1.8B 模型，显著降低小模型左右栏混行错位风险（单栏页保持整页送入，不产生多余显存开销）。
* **GPU 线 + 后台 S2/写 PDF 线双线流水线**：
  * **线 A（本地 GPU 线）**：连续执行 `PP-OCRv4 目录初筛 + 二分 page_map + 本地 PaddleOCR-VL-1.8 S1`；一本书 S1 完成后立即交出原始文本，GPU 马不停蹄开跑下一本书，零空转等待。
  * **线 B（后台异步线）**：在独立线程池异步完成 `S2 JSON PATCH 文本审查 + PyMuPDF 书签写入`。
* **稳健容错与兜底机制**：
  * 单页空白或无目录行自动跳过不中断整本书；目录初筛未命中时直接复用本地 S1 兜底；S2 `PATCH` 删减过大（`>25%`）或 JSON 解析异常时自动保留一阶段预对齐目录（`PATCH_IGNORED_KEEP_JOINED`）。

---

## 系统架构与双线流水线

```mermaid
flowchart TB
    IN["输入：单本 PDF / 文件夹"] --> CHK["0. 清单预判 (attachments.py)<br/>检测现有书签数与纯数字乱码占比"]
    CHK -->|"已有正常书签"| SKIP["跳过：不创建输出目录"]
    CHK -->|"需处理 / --force"| LINEA

    subgraph LINEA["线 A：本地 GPU 串行流水线 (模型进程内常驻复用，零空转)"]
        direction TB
        A1["PP-OCRv4 窄带锚点 + 二分 page_map.json"]
        A2["PP-OCRv4 前置页目录初筛<br/>+ 目录首页定位 (未命中直接本地兜底)"]
        A3["纯 Pillow 双栏自动拆栏<br/>PaddleOCR-VL-1.8 逐页提取目录文本"]
        A1 --> A2 --> A3
    end

    subgraph LINEB["线 B：后台异步审查与落盘线 (2 线程并行)"]
        direction TB
        B1["Python 确定性预对齐<br/>+ S2 轻量文本模型 JSON PATCH 审查"]
        B2["PyMuPDF set_toc 写入标准书签<br/>+ 生成 .toc_summary.md 与清单"]
        B1 --> B2
    end

    LINEA -->|"书 i 的 S1 完成立即交出，GPU 马上跑书 i+1"| LINEB
    LINEB --> OUT["输出成品 PDF + 处理报告"]
```

---

## 环境要求与安装

> [!IMPORTANT]
> 需配备 **NVIDIA 独立显卡（建议显存 ≥ 8GB）** 与对应 CUDA 版本的 `paddlepaddle-gpu`。

```bash
git clone https://github.com/yuanmyuanmyuan/pdf-toc-local.git
cd pdf-toc-local
python -m venv .venv
# Windows 激活
.\.venv\Scripts\activate

# 1. 根据本机 CUDA 版本安装 paddlepaddle-gpu（以 CUDA 12.6 为例）
pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

# 2. 安装 PaddleOCR（含 PaddleOCR-VL-1.8 支持）与其余依赖
pip install -r requirements.txt
```

---

## 配置与使用

### 1. API 配置（`llm.json`）

复制 `llm.example.json` 为 `llm.json`（本地模式下 `content_*` 仅用于极便宜的二阶段纯文本审查）：

```json
{
  "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "api_key": "sk-your-key",
  "model": "qwen3-vl-plus",
  "content_api_base": "https://api.deepseek.com/v1",
  "content_api_key": "sk-your-deepseek-key",
  "content_model": "deepseek-flash",
  "stage1_backend": "local_vl",
  "llm_timeout_sec": 900
}
```

### 2. 启动图形界面（GUI）

```bash
python -m pdf_toc_local
```

### 3. 命令行批处理（CLI）

```bash
# 默认使用本地 PaddleOCR-VL-1.8 提取一阶段目录
python -m pdf_toc_local --input "E:\books\demo.pdf" --output "E:\out" --config llm.json

# 批量处理整个文件夹（自动启用 GPU 线 + 后台异步 S2/落盘线）
python -m pdf_toc_local --input "E:\books" --output "E:\out" --config llm.json --force

# 可选切换回云端视觉一阶段
python -m pdf_toc_local --input "E:\books" --output "E:\out" --config llm.json --stage1-backend cloud_vlm
```

---

## 目录结构

```text
pdf-toc-local/
├── pdf_toc_local/
│   ├── __main__.py           # python -m pdf_toc_local 入口
│   ├── main.py               # GUI + CLI 异步双线主程序
│   ├── local_vl.py           # PaddleOCR-VL-1.8 单例缓存、双栏自动拆栏与结果解析
│   ├── ocr_runtime.py        # PP-OCRv4 GPU 运行时管理
│   ├── page_map.py           # 印刷页码 ↔ 物理页码二分偏移锚定
│   ├── toc_scan.py           # 全页 OCR 目录候选初筛
│   ├── toc_recognition.py    # 拆分式 S1 提取 + S2 JSON PATCH 审查
│   ├── toc_apply.py          # Markdown 书签解析与 PyMuPDF 写入
│   ├── llm_client.py         # 文本/视觉 API 客户端与 JPEG 压缩
│   └── attachments.py        # 书签统计预判与附件清理
├── llm.example.json          # 配置模板
└── requirements.txt
```

## License

MIT License
