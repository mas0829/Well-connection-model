# `tools/sim_mcp` — Phase 1–3 常驻数模解析缓存与统一 MCP 服务底座

本目录在**零修改** [tools/intersect_parser](./tools/intersect_parser) 原有 21 个脚本核心代码的前提下，提供 Phase 1–3 统一 MCP 服务与自然语言编排底座：

1. **Python 3.7 常驻缓存引擎（[worker_py37.py](./tools/sim_mcp/worker_py37.py)）**：
   - 将 `.SMSPEC` 字典、`.h5` 文件句柄与 `/general/time` + 向量 LRU、`grid_index.npz`、`*_IX.ixf` 射孔事件索引、`.INIT`/`.X####` 记录偏移目录、`.UNALN` 字节偏移索引以及 `.afi` 依赖树常驻内存（并在文件 `mtime/size` 变化时自动失效重建）。
2. **白名单安全改卡引擎（[deck_editor.py](./tools/sim_mcp/deck_editor.py)）**：
   - 仅支持 5 类模板：`injection_csv`、`ixf_welopen`、`ixf_pimult`、`sector_data_patch`、`afi_include_variant`。默认 `dry_run=True` 预览 `unified_diff` 与物理范围预检，拒绝未授权覆写生产主控文件。
3. **Trace 审计账本（[trace_logger.py](./tools/sim_mcp/trace_logger.py)）**：
   - 每次调用落盘 `traces/<run_id>/trace.jsonl`，支持一键生成苹果简约风 `trace_report.html` 与 `trace_report.md`。
4. **OpenAI 兼容模型网关（[llm_gateway.py](./tools/sim_mcp/llm_gateway.py) + [llm_profiles.yaml](./tools/sim_mcp/llm_profiles.yaml)）**：
   - 原生支持 `deepseek_api`（`deepseek-chat` / `deepseek-reasoner`）、`intranet_ollama`、`intranet_vllm` 与自定义端点，API Key 仅通过环境变量注入（如 `$env:DEEPSEEK_API_KEY`）。
5. **官方 MCP Server（[server.py](./tools/sim_mcp/server.py)）**：
   - 暴露 **22 个强类型 MCP 工具**（Phase 1 查数/改卡/验证/Trace 12 个 + Phase 2 扇区切片/白名单措施含 `new_well`/OPM 求解/对账 4 个 + Phase 3 独立分离优化作业/状态/取消/故障自愈/人工闸门 INTERSECT 导出/报告综合 6 个）与 2 个 MCP 资源，支持 `stdio`、`streamable-http` 和 `sse`。
6. **自然语言编排、报告综合与三步 Web 工作台（[nl_agent.py](./tools/sim_mcp/nl_agent.py) + [report_synthesizer.py](./tools/sim_mcp/report_synthesizer.py) + [workbench_server.py](./tools/sim_mcp/workbench_server.py)）**：
   - 接通 `ModelGateway.run_tool_loop` 与 `reporter` 角色，并提供独立苹果简约风三步 Web 工作台（默认 `uvicorn workbench_server:app --port 8027`，零侵入冻结的 `workover-import-pilot/`）。

---

## 快速启动与客户端接入

### 1. 手动试启动（PowerShell）

```powershell
powershell -ExecutionPolicy Bypass -File "./tools\sim_mcp\run_mcp_server.ps1" -Transport stdio
```

### 2. 在 Antigravity / Codex / Claude Code 中配置 MCP

```json
{
  "mcpServers": {
    "reservoir-sim-base": {
      "command": "python",
      "args": [
        "-B",
        "./tools\\sim_mcp\\server.py",
        "--transport",
        "stdio",
        "--worker-python",
        "python"
      ],
      "env": {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SIM_MCP_LLM_PROFILE": "deepseek_api"
      }
    }
  }
}
```

### 3. 运行 Phase 1 自动化测试

```powershell
& "python" -B -m unittest discover -s "./tools\sim_mcp\tests" -p "test_*.py" -v
```
