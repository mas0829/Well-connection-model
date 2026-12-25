# `pymrst` · GPSNet 油藏智能注水闭环开发平台

`pymrst` 是基于 MATLAB Reservoir Simulation Toolbox (`MRST-2026a`) 核心模块移植并拓展的纯 Python 油藏数值模拟与智能注水优化平台，集成了**全隐式油水两相 AD 求解器**、**ECLIPSE 读卡器**、**无死端 GPSNet 物理网络代理与伴随优化引擎**、**多实现鲁棒/在线闭环同化（CLRM）**、**Hybrid 神经残差与大模型诊断**以及**本地 Web 交互工作台**。

---

## 文档导航

| 文档 | 目标读者 | 核心内容 |
| :--- | :--- | :--- |
| **[日常操作与新数模文件接入指南](docs/日常操作与新数模文件接入指南.md)** | 日常使用者与开发者 | 运行环境配置、Web 工作台实操、9 个基准脚本与 6 个示例脚本参数速查、Python API 索引、**全新 ECLIPSE 数模文件接入分步指南与格式约束清单**、FAQ 排查 |
| **[代码模块关系与使用进阶路径](docs/代码模块关系与使用进阶路径.md)** | 深度用户与二次开发者 | 6 层架构与“非侵入式外挂”设计、8 大包与 `opt/` 19 子模块依赖图谱、数据对象与 Studio 产物血缘、**L0→L5 六阶使用与开发进阶路径** |
| **[GPSNet 项目全景与进展通俗指南](docs/GPSNet_项目全景与进展通俗指南.md)** | 项目成员与决策者 | 技术路线原理、Phase 1–3 全链路成果汇总、9 份基准报告关键指标与核心成果图导览 |

---

## 快速启动

### 1. 环境准备（Windows PowerShell / Anaconda）

要求 Python `>=3.7`（工作区默认使用 `D:\Anaconda3\python.exe`），依赖 `numpy>=1.15`、`scipy>=1.1`，Web 与绘图依赖 `flask`、`werkzeug`、`matplotlib`，测试依赖 `pytest>=3.8`（`torch` 为可选依赖，缺失时 `.npz` 权重桥接与 Hybrid 伴随优化仍可纯 NumPy 运行）。

```powershell
$env:PATH = "D:\Anaconda3;D:\Anaconda3\Library\mingw-w64\bin;D:\Anaconda3\Library\usr\bin;D:\Anaconda3\Library\bin;D:\Anaconda3\Scripts;" + $env:PATH
cd 'd:\神经网络为油藏开发赋能\pymrst'
```

### 2. 启动 Web 交互工作台（推荐）

```powershell
python -m pymrst.web --host 127.0.0.1 --port 8050
```

浏览器打开 `http://127.0.0.1:8050/`，即可使用：
- **工作台总览与全景指南 / 报告浏览中心 / 多报告横向对比**（只读浏览 `reports/` 下 9 套基准报告）
- **交互计算工坊（Presets 模式）**：8 个免外部数据即可体验的交互模块
- **真实模型闭环工作室（Studio · Stage 0–4）**：导入任意兼容的 ECLIPSE `.DATA`/`.INC`/`.GRDECL` 与观测 CSV，跑通标定、无死端拓扑、劈分、配注与措施优化、多实现鲁棒/闭环及 Hybrid/AI 诊断

### 3. 轻量级自检命令（无需外部 Egg 数据）

```powershell
# 1. 校验 25 个锁定核心与基线报告文件的 SHA-256 完整性
python -c "from pymrst.web.safety import verify_protected_files; r = verify_protected_files(); assert r['all_match'], r; print('25/25 protected OK')"

# 2. Web 应用健康检查
python -c "from pymrst.web import create_app; app = create_app(); c = app.test_client(); print(c.get('/api/health').get_json())"

# 3. 运行自包含快速单元测试
python -m pytest tests/test_step1_units_utils.py tests/test_web_studio_api.py -v

# 4. 运行自包含示例脚本
python examples/buckley_leverett_1d.py
python examples/ad_oilwater_fivespot.py
```

---

## 目录结构索引

```text
pymrst/
├── pyproject.toml                   # 包元数据与基础依赖声明 (requires-python >= 3.7)
├── README.md                        # 本入口索引文档
├── docs/
│   ├── 日常操作与新数模文件接入指南.md  # 日常实操与新数模接入分步手册
│   ├── 代码模块关系与使用进阶路径.md    # 模块调用依赖图谱、产物血缘与 L0-L5 进阶路径
│   └── GPSNet_项目全景与进展通俗指南.md # 项目全景与9套报告通俗解读（Web 指南页数据源）
├── pymrst/
│   ├── core/                        # 网格、几何、岩石、传导率、边界条件、井、状态
│   ├── incomp/                      # 不可压缩 TPFA 与顺序饱和度输运
│   ├── ad/                          # [SHA-256 锁定] 全隐式 AD 油水两相流与通用伴随
│   ├── network/                     # [SHA-256 锁定] 原生 1D 井间管网模型
│   ├── io/                          # ECLIPSE .DATA/.INC/.GRDECL 读卡与问题初始化
│   ├── opt/                         # 19 个算法子模块（提速/标定/相渗/拓扑/措施/鲁棒/CLRM/Hybrid/LLM）
│   ├── torch_physics/               # 物理残差、可行域投影、.npz 权重桥接与可选 PyTorch 封装
│   └── web/                         # Flask Web 工作台与 Real-Model Studio (Stage 0–4)
├── benchmarks/                      # 9 个基准评估与报告生成脚本
├── examples/                        # 6 个教学与快速预检示例（含 egg_oilwater_ad.py）
├── reports/                         # 9 套正式评估报告与图表（egg_gpsnet_123 含 15 个 SHA-256 锁定文件）
├── tests/                           # 单元测试、MATLAB 对拍、黑盒验收与 Web E2E 测试
├── tools/                           # [扩展] INTERSECT 解析转换、3D OPM 扇区切片、22 工具 MCP 与双环多目标优化
└── workspaces/                      # Web Studio 工程项目隔离存储目录
```

---

## 扩展工具链：`tools/`（INTERSECT 解析 + 3D OPM 扇区 + MCP/AI 优化）

在保持 `pymrst/` 核心代码零改动的前提下，本分支新增了顶层 [tools/](tools/README.md) 目录，补齐“1D GPSNet 快筛 ↔ 3D OPM Flow 扇区精算 ↔ 人工闸门终审”多保真度闭环：
- **`tools/intersect_parser/`**：`.gsg -> .EGRID`、`.X#### <-> .UNRST`、`.h5 -> .UNSMRY`、`.UNALN` 流线劈分与 `pymrst` 桥接器；
- **`tools/sector_builder/`**：三维黑油扇区切片、WSL2 `OPM Flow` 并行适配器、5 类白名单三维措施模板（补孔/堵水/侧钻/配注/新井 + `ACTIONX` 定时排程）与 `WPIMULT` 对账标定；
- **`tools/sim_optimizer/`**：统一 `SolverAdapter`（含可插拔 `JutulDarcyAdapter` 接口）、独立分离作业队列、`.PRT` 故障自愈、RBF+Ridge 双环多目标 Pareto 寻优与人工闸门 INTERSECT 导出器；
- **`tools/sim_mcp/`**：常驻内存缓存、22 个强类型 MCP 工具（支持 DeepSeek/Ollama/vLLM）、Trace 审计账本与独立苹果风三步 FastAPI Web 工作台（`port 8027`）。详细用法见 [tools/README.md](tools/README.md)。

---

## 新数模文件接入快速提示

1. **推荐入口**：使用 Web Studio（`Stage 0 -> Stage 4`）或 Python API（`init_eclipse_problem_ad` + `build_dead_end_free_gpsnet` + `GPSNetCalibrator`）；可用 `python examples/egg_oilwater_ad.py --deck <你的.DATA> --steps 10` 做 3D 前向预检。
2. **注意脚本差异**：`benchmarks/*egg*.py` 硬编码了 Egg 12 井和 `EGG_15_EDGES`，不可直接用于新油田。
3. **关键格式核查**：`PROPS` 须包含 `PVTW`、`PVDO`/`PVCDO`、`SWOF`（或 `SWFN`+`SOF2`）；若 `.DATA` 含子目录 `INCLUDE`，请将目录树放入 `workspaces/<project_id>/uploads/` 后用 `deck_rel_path` 导入；观测 CSV 须使用**英文逗号**分隔。完整细则请查阅 [日常操作与新数模文件接入指南（第 4 章）](docs/日常操作与新数模文件接入指南.md)。
