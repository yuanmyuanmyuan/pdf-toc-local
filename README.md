# PDF-TOC-Ultra：基于 OCR + 两阶段大模型的 PDF 智能目录生成工具

一个面向**无目录 / 目录混乱 / 扫描版电子书与技术文档**的批量 PDF 书签（Outline）自动识别与写入工具。

结合 **GPU 加速 PaddleOCR（PP-OCRv4）**、**视觉大模型（VLM）并发分组识别** 与 **二阶段快速审查修正**，自动完成「待处理预判 → 正文页码偏移锚定 → 目录页初筛与首页定位 → 两阶段目录提取与兜底 → 标准 PDF 书签写入与清单回迁」全流程，并提供 Tkinter 桌面 GUI 界面。

---

## 核心特性

* **智能预判（清单判断）**：支持单文件或整目录递归扫描，仅在「无任何书签」或「纯数字标题书签 ≥ 20 条且占比 ≥ 80%」时触发处理，避免误伤已有正常大型目录的书籍；支持只输出预判清单而不调用 OCR/大模型。
* **印刷页码 ↔ 物理页码二分偏移锚定（`page_map.py`）**：结合视觉大模型中间页锚点（含 OCR 交叉校验）与页眉/页脚窄带二分 OCR 观测，自动定位扫描书封面/序言偏移以及缺页/插页导致的分段偏移变化；内置公式单位与图表编号噪点过滤，并对无页码彩图/篇章隔页执行邻近锚点分段插值。
* **单次全页 OCR 初筛 + 物理页码水印选页（`toc_scan.py`）**：单次全页 OCR 同时复用文本框几何坐标统计右侧/底部页码密度，对长目录连续候选段自动裁剪，并在候选图顶部加盖红底白字 `PHYSICAL_PAGE = <N>` 物理页码横幅，引导视觉模型跳过「简明目录」直达「详细目录」首页，彻底杜绝将图片序号误判为物理页码。
* **两阶段识别与并发加速（`toc_recognition.py`）**：
  * **一阶段（VLM 密度均衡并发识别）**：基于目录页行数密度动态规划拆分最多 `max_workers`（默认 10）个连续页码组并发请求视觉模型，采用紧凑 `标题 | 页码` 格式 + JPEG 压缩传输（单组失败自动重试 3 次），大幅降低输出 Token 与网络延迟。
  * **二阶段（非思考模式 PATCH 增量审查）**：拼接后由轻量文本模型以 JSON `PATCH` 增量补丁方式快速校验层级与错漏（自带破坏性补丁自动回滚保护）；无误直接返回 `OK` 零改写，耗时仅 1~6 秒，并同步生成目录摘要 `.pdf.toc_summary.md`。
* **正文前全页自动兜底 + 多页防截断补全**：当初筛无候选或首页回复异常时，自动将第 1 页至正文首页前一页打包送入视觉模型定位实际目录页；若检测到多页长目录单次输出发生“简目截断”，自动切换回两阶段并发分组提取完整详目。
* **工程化产物与一键回迁**：每本处理的 PDF 独立落盘至 `输出根目录/书名/`，完整记录 `process_manifest.json`、`process_report.txt`、`llm_trace.md`、`toc_clean.md`；支持按处理清单将成功件整批回迁至源目录。

---

## 系统架构与核心流程图

```mermaid
flowchart TB
    IN["输入：单本 PDF / 文件夹"] --> CHK["0. 清单预判<br/>attachments.py / main.py<br/>检测现有书签数与纯数字乱码占比"]
    CHK -->|"已有正常书签"| SKIP["跳过：不生成输出目录"]
    CHK -->|"需处理 / --force"| PROF["1. 语种与文本画像<br/>toc_scan.py: detect_doc_profile<br/>抽样 5 页判定简/繁/英文 & 嵌入式文本检测"]

    subgraph PM["2. 印刷页码 ↔ 物理页码锚定 (page_map.py)"]
        direction TB
        PM1["中间页 VLM 三页锚点 (M-3, M, M+3)<br/>+ 窄带 OCR 交叉校验防错锚"]
        PM2["页眉/页脚 6 区域二分 OCR 观测<br/>过滤公式/单位/图表噪点"]
        PM3["一致性过滤 + 线性区间确认<br/>无页码插图页邻近分段插值"]
        PM1 --> PM2 --> PM3
    end

    PROF --> PM

    subgraph TS["3. 目录候选初筛与首页定位 (toc_scan.py)"]
        direction TB
        TS1["1..body_start-1 单次全页 OCR<br/>复用文本框坐标统计右侧/底部页码密度"]
        TS2["关键词 + 页码密度命中候选<br/>连续长目录段只保留前段送审"]
        TS3["图片顶部加盖红底白字<br/>PHYSICAL_PAGE = N 水印送 VLM 选首页"]
        TS1 --> TS2 --> TS3
    end

    PM --> TS

    subgraph TR["4. 两阶段目录提取与兜底 (toc_recognition.py + llm_client.py)"]
        direction TB
        S1["一阶段：按行数密度 DP 拆分为 ≤10 组<br/>JPEG Q85 压缩并发请求 VLM → 紧凑格式 标题 | 页码"]
        NORM["Python 确定性预规范化<br/>合并裸章号徽章、去引导点、统一缩进"]
        S2["二阶段：非思考模式文本模型审查<br/>输出 JSON PATCH 增量补丁 + 破坏性回滚保护"]
        FB["正文前全页兜底<br/>初筛失败或长目录简目截断时自动切换"]
        S1 --> NORM --> S2
    end

    TS -->|"定位到目录首页"| S1
    TS -->|"无候选 / 回复异常"| FB

    S2 --> APPLY["5. 书签解析与落盘 (toc_apply.py)<br/>序言页码防越界钳制 + PyMuPDF set_toc 写入"]
    FB --> APPLY
    APPLY --> OUT["输出成品 PDF + .toc_summary.md<br/>+ process_manifest.json / 调试中间产物"]
```

---

## 实现思路详解

全彩扫描版教材与学术书籍的目录识别，主要面临五大工程痛点：**页码偏移与缺页跳变**、**简明目录干扰详细目录**、**双栏与装饰性章号排版**、**长目录 VLM 输出截断与高延迟**、以及**模型审查阶段的过度改写或思考耗时**。本工具针对每个环节设计了确定性算法与大模型协同机制：

### 1. 页码映射与分段偏移锚定（`page_map.py`）
* **嵌入式文本零 OCR 快速通道**：若 PDF 页内本身含可提取文本（`page.get_text("words")`），直接按坐标读取页眉/页脚候选文本，跳过图片渲染与 OCR。
* **VLM 中间锚点 + OCR 交叉校验**：截取书本正中连续 3 页（`M-3`、`M`、`M+3`）交由视觉模型读取印刷页码，推算初始 `offset`，并在二分前先用窄带 OCR 校验中间页，防止封面/版权页算术误判把整个二分区间带偏。
* **6 区域窄带二分 OCR + 噪点过滤**：仅裁剪页面顶部与底部的左/中/右共 6 个窄带进行 OCR，结合正则剔除正文句子片段、物理/化学单位、年份与图表编号等伪页码；对相邻线性区间自动确认线性关系，对无页码的彩图页/篇章页执行邻近锚点分段插值。

### 2. 单次全页 OCR 初筛与物理页码水印（`toc_scan.py`）
* **单次 OCR 复用几何坐标**：对第 `1` 页至 `body_start - 1` 页只执行一次全页 OCR，直接从返回的文本框坐标统计右侧/底部页码密度，避免重复裁图识别。
* **防“简目”误判双保险**：很多教材先有 1~2 页“简明目录”，紧接着才是 5~15 页“详细目录”。初筛在送往视觉模型选页前，会在每张候选图顶部绘制高对比度红底白字 `PHYSICAL_PAGE = <N>` 横幅，明确要求模型跳过简目、返回详细目录第 1 页的横幅物理页码，杜绝把书上印的罗马数字/图片序号当成 PDF 物理页码。

### 3. 一阶段：密度均衡并发 + 确定性预处理（`toc_recognition.py` / `llm_client.py`）
* **动态规划密度均衡分组（`_build_density_balanced_groups`）**：不同目录页条目密度差异极大（扉页只有几行，详目单页可达 60+ 行）。通过动态规划按各页候选行权重把连续页拆成最多 `max_workers`（默认 10）个负载接近的页码组并发请求，避免少数超密页拖慢整体长尾耗时。
* **紧凑格式 + JPEG 压缩**：提示词要求 VLM 直接输出无引导点线的 `标题 | 页码` 格式，减少约 40%~60% 无效点线 Token；上传图片由原始 PNG 转为 JPEG Q85 压缩，显著降低上传耗时与超时风险。
* **Python 确定性预规范化（`pre_normalize_toc_groups`）**：在进入二阶段前，先由 Python 自动处理常见版式瑕疵——例如把双栏/彩色章徽章拆成的两行（`第 5 章 | 135` + `自然资源地理 | 135`）合并为 `第 5 章 自然资源地理 | 135`，剔除纯页码杂音行并统一缩进层级。

### 4. 二阶段：非思考模式 JSON `PATCH` 增量审查
* **关闭深度思考 + 差异补丁**：二阶段无需重新全文生成目录，默认使用轻量文本模型（如 `deepseek-flash` / `qwen3.7-flash`）并强制关闭思考模式（同时适配 DeepSeek `thinking.type=disabled` 与百炼 `enable_thinking=false`）。若无错直接返回 `OK`；若发现错位、错别字或层级错误，仅输出结构化 JSON `PATCH`（支持 `replace` / `insert_after` / `delete`），将二阶段耗时从数十秒压缩至 **1~6 秒**。
* **破坏性补丁回滚保护**：代码层内置安全校验，若单次 `PATCH` 删除比例超过 25% 或出现异常结构，自动丢弃补丁并回滚至一阶段预规范化结果，保证只修正不误删。

### 5. 正文前兜底与前缀页码钳制（`toc_recognition.py` / `toc_apply.py`）
* **自动兜底与防简目截断**：若初筛未命中候选页或首页选页失败，自动打包正文前全部页面送 VLM 一次性提取；若检测到多页长目录却只输出极少条目（简目截断），自动切换回并发详目提取模式。
* **序言/前言页码防越界**：目录前段「前言 / 致谢 / 译者序」常使用罗马数字或独立编排（容易与正文第 1 章之后的高页码混淆），写入书签前会自动检查第 1 个正文章节的物理页码，防止前导条目跳转越界到正文中后段。

---

## 目录结构

```text
pdf-toc-ultra/
├── AGENTS.md                      # AI 编程助手环境适配与部署指引
├── README.md
├── LICENSE
├── requirements.txt
├── llm.example.json               # 两阶段大模型 API 配置模板
├── pdf_toc_ultra/
│   ├── __init__.py
│   ├── __main__.py                # python -m pdf_toc_ultra 入口
│   ├── main.py                    # Tkinter GUI、CLI 无头批处理与清单回迁
│   ├── ocr_runtime.py             # PaddleOCR (PP-OCRv4) GPU/CPU 自动初始化与实例缓存
│   ├── page_map.py                # 页眉页脚二分 OCR 观测、缺页分段映射与邻近插值
│   ├── toc_scan.py                # 单次全页 OCR 目录候选扫描与语种检测
│   ├── toc_recognition.py         # 一阶段分组并发识别、二阶段审查与正文前兜底
│   ├── llm_client.py              # OpenAI 兼容视觉/文本接口客户端与线程安全 Trace 记录
│   ├── toc_apply.py               # 目录 Markdown 解析与 PyMuPDF 书签写入
│   └── attachments.py             # PDF 书签统计、清理与附件清理工具
└── tests/
    ├── test_fallback.py           # 正文前兜底、多页防截断与容错解析单元测试
    ├── test_optimizations.py      # 页眉页脚去噪、分段插值、候选裁剪与水印单元测试
    └── test_path_safety.py        # Windows 路径末尾空格/句点安全处理测试
```

---

## 快速开始

### 1. 环境准备

建议使用 Python 3.10+ 虚拟环境：

```bash
git clone https://github.com/yuanmyuanmyuan/pdf-toc-ultra.git
cd pdf-toc-ultra

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> **硬件要求（必须使用 NVIDIA GPU）**：本工具需要连续执行二分页眉页脚 OCR 与前段全页目录扫描，**必须安装 `paddlepaddle-gpu`（NVIDIA 独立显卡）**；CPU 版耗时极长，实际基本无法使用。请先运行 `nvidia-smi` 查看右上角 `CUDA Version`，按显卡架构选择对应安装源：

```bash
# 1) RTX 20/30/40 系等（CUDA Version >= 12.6，推荐默认，自带 CUDA/cuDNN 运行库）：
pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

# 2) RTX 50 系（Blackwell 架构，CUDA Version >= 12.8）：
pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu129/

# 3) 老驱动/老卡（CUDA Version 11.x）：
pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
```

> **使用 AI 编程助手（Antigravity / Cursor / Claude Code / Codex 等）一键部署**：
> 仓库根目录已内置 [`AGENTS.md`](AGENTS.md)。直接把下面这句话发给你的 AI 助手即可自动适配显卡完成安装：
>
> ```text
> 请阅读本仓库的 AGENTS.md 和 README.md：先用 nvidia-smi 检查我的 NVIDIA 显卡型号和 CUDA 版本，创建虚拟环境，安装 requirements.txt 以及匹配我显卡架构的 paddlepaddle-gpu（严禁装成 CPU 版），验证 GPU 可用并运行单元测试。
> ```

### 2. 配置大模型 API

复制配置模板并填入你的 OpenAI 兼容 API Key（例如阿里云百炼 DashScope）：

```bash
cp llm.example.json llm.json
```

编辑 `llm.json`（该文件已被 `.gitignore` 忽略，不会被提交到仓库）：

```json
{
  "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "api_key": "YOUR_STAGE1_VLM_API_KEY",
  "model": "qwen3-vl-plus",
  "content_api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "content_api_key": "YOUR_STAGE2_LLM_API_KEY",
  "content_model": "qwen3.7-flash",
  "llm_timeout_sec": 900,
  "max_workers": 10,
  "retain_intermediates": true
}
```

* **一阶段（视觉模型）**：使用 `api_base`、`api_key`、`model`（推荐 `qwen3-vl-plus` 或同级别多模态视觉模型）。
* **二阶段（审查模型）**：使用 `content_api_base`、`content_api_key`、`content_model`（默认 `qwen3.7-flash`，关闭思考模式快速审查）。

### 3. 启动程序

#### 方式一：桌面图形界面（GUI 模式）

```bash
python -m pdf_toc_ultra
```

在弹出的界面中：
1. 选择单本 PDF 或包含多本 PDF 的根目录；
2. 可先点击 **「清单判断」** 预览待处理书单与原因（不调用 OCR/API）；
3. 指定输出目录，点击开始批量处理（如需重写已有目录，勾选「强制清除现有目录并重新处理」）；
4. 处理完成后，可通过 **「回迁成功件」** 按 `process_manifest.json` 整批覆盖回迁。

#### 方式二：无界面命令行（CLI 模式，适合 SSH / 批处理脚本）

```bash
# 处理单本 PDF 或整个文件夹
python -m pdf_toc_ultra --input ./books --output ./out --config ./llm.json

# 强制清除已有目录并重新识别，且不保留中间目录
python -m pdf_toc_ultra -i ./books -o ./out --force --no-keep-intermediates
```

---

## 实测效果

测试配置：一阶段视觉模型 `qwen3-vl-plus`（百炼）+ 二阶段文本审查 `deepseek-flash`（关闭思考模式，JSON PATCH 增量审查）+ `max_workers=10` + `PP-OCRv4 GPU`。所有测试书均预先清空原书全部书签至 0 条后进行端到端测试。

### 1. 双显卡端到端实测汇总

| 测试显卡 | 测试书籍 | 总页数 | 原书书签 | 自动识别书签 | 页码偏移 | 总耗时 | 效果说明 |
| --- | --- | :-: | :-: | :-: | :-: | :-: | --- |
| **RTX 5070 Ti**（台式机） | 《地理学与生活：全彩插图第11版》 | 542 页 | 406 条 | **425 条**（三级） | `offset=23` | **38.8s** | 跳过第 12 页简目直达详目，全书 13 章物理页码零误差，二阶段自动纠正错位小节与错别字 |
| **RTX 5070 Ti**（台式机） | 《物理学与生活》 | 400 页 | 纯数字乱码 | **515 条**（三级） | `offset=14` | **45.2s** | 跳过简目提取完整 8 页详目，正文首页 15 零误差，缺页数 0 |
| **RTX 3060 Laptop**（野兽模式） | 《心理学与生活（第19版）》 | 679 页 | 24 条（仅一级） | **399 条**（三级） | `offset=34` | **56.4s** | 精准命中第 1 章物理页 35，还原完整三级目录，缺页数 0 |
| **RTX 3060 Laptop**（野兽模式） | 《气象学与生活》 | 394 页 | 427 条 | **421 条**（三级） | `offset=12` | **56.5s** | 完整识别 6 页详目（含知识窗），层级与页码精准对齐，缺页数 0 |
| **RTX 3060 Laptop**（野兽模式） | 《生物学与生活 原书第10版》 | 506 页 | 492 条 | **595 条**（三级） | `offset=19` | **75.2s** | 14 页高密度目录按密度拆 10 组并发识别，第 1 章物理页 20 精准命中，缺页数 0 |

### 2. 分阶段耗时明细

| 测试显卡 | 测试书籍 | 语种探测 `profile` | 页码映射 `page_map` | 目录初筛 `toc_scan` | 首页判定 `start_sel` | 一阶段识图 `S1` | 二阶段审查 `S2` | 写入书签 `write` | 总耗时 |
| --- | --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **RTX 5070 Ti** | 《地理学与生活》 | 5.0s* | 7.2s | 4.1s | 2.1s | 17.4s | 2.8s | 0.2s | **38.8s** |
| **RTX 5070 Ti** | 《物理学与生活》 | 1.3s | 6.8s | 3.1s | 1.6s | 31.0s | 1.2s | 0.2s | **45.2s** |
| **RTX 3060 Laptop** | 《心理学与生活》 | 3.3s | 11.9s | 13.4s | 3.8s | 17.4s | 6.3s | 0.2s | **56.4s** |
| **RTX 3060 Laptop** | 《气象学与生活》 | 3.0s | 12.3s | 6.2s | 1.6s | 32.0s | 1.3s | 0.1s | **56.5s** |
| **RTX 3060 Laptop** | 《生物学与生活》 | 3.6s | 13.6s | 10.2s | 1.5s | 44.7s | 1.5s | 0.2s | **75.2s** |

> \* 注：批量首本的 `profile` 阶段包含一次性 PaddleOCR GPU 模型冷启动加载时间；后续书籍复用进程内模型缓存。笔记本端建议插电并开启高性能/野兽模式以释放完整 GPU 算力（实测较安静模式本地 OCR 提速 2.3x）。

---

## 运行单元测试

```bash
python -m unittest discover -s tests -v
```

---

## 输出产物说明

每本实际处理的 PDF 会保存在 `输出根目录/<书名>/` 下：

* `<书名>.pdf`：已写入标准书签目录的成品 PDF
* `<书名>.pdf.toc_summary.md`：二阶段生成的目录内容概括与审查状态
* `process_report.txt` / `process_manifest.json`：处理耗时、状态与回迁清单
* `.work_*/`（开启 `retain_intermediates` 时保留）：`toc_page_results/`、`toc_pages_joined.md`、`toc_clean.md`、`toc_fallback.json`、`llm_trace.md` 等完整调试中间件

## License

[MIT](LICENSE)
