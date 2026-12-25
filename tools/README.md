# `tools/` — INTERSECT Parsing, 3D OPM Flow Sector Slicing, MCP Server & Multi-Objective Optimization

This directory complements `pymrst` (1D GPSNet proxy + 2-phase AD solver) with a modular **multi-fidelity 3D simulation, AI/MCP orchestration, and dual-loop optimization stack**:

| Module | Role | Key Capabilities |
| :--- | :--- | :--- |
| **`tools/intersect_parser/`** | Commercial Binary I/O & Converters | Pure-Python streaming parsers & converters for SLB INTERSECT/ECLIPSE binaries (`.gsg -> .EGRID`, `.X#### <-> .UNRST`, `.h5 -> .UNSMRY`, `.UNALN` streamline allocation, `.INIT` catalogs, well-cell queries, and `pymrst` GPSNet bridge) |
| **`tools/sector_builder/`** | 3D Black-Oil Sector Slicing & OPM Flow Adapter | Slices 3D corner-point sectors from restart states into standard ECLIPSE/OPM `.DATA` decks with Imbibition/Drainage Corey relperm, endpoint scaling, outer-boundary pressure pseudo-wells, `WPIMULT` BHP calibration, WSL2 `OPM Flow` MPI execution, and 5 whitelist 3D measure templates (`reperf`, `water_shutoff`, `sidetrack`, `injection_adjust`, `new_well`) with `ACTIONX` scheduling |
| **`tools/sim_optimizer/`** | Dual-Loop Multi-Objective Optimizer & Auto-Heal | Unified `SolverAdapter` (`OpmFlowAdapter`, `PymrstGpsnetAdapter`, pluggable `JutulDarcyAdapter` stub), crash-safe detached OS-process `BackgroundJobManager`, `.PRT` fault diagnoser & auto-healer, Gaussian RBF + Ridge surrogate-assisted Pareto optimizer, and Human-Gate 2 full-field INTERSECT patch exporter |
| **`tools/sim_mcp/`** | Resident Cache, 22-Tool MCP Server & 3-Step Web Workbench | Persistent resident index cache, whitelist safe deck editor (`dry_run=True` default), `trace.jsonl` + `human_gate` audit ledger, OpenAI-compatible `ModelGateway` (DeepSeek / Ollama / vLLM), 22-tool official `FastMCP` server, NL orchestrator (`nl_agent.py`), grounded report synthesizer (`report_synthesizer.py`), and standalone 3-step FastAPI Web Workbench (`workbench_server.py`) |

---

## Quick Start (Zero Proprietary Data Required)

1. Copy `tools/.env.example` to `.env` (optional; set `DEEPSEEK_API_KEY` or local Ollama URL for live LLM features, and `RES_SIM_CASE_DIR` if connecting your own INTERSECT case).
2. Install optional dependencies from `tools/requirements-sim-tools.txt`:
   ```bash
   pip install -r tools/requirements-sim-tools.txt
   ```
3. Run the self-contained offline unit test suites:
   ```bash
   python -B tools/sector_builder/tests/test_sector_builder.py
   python -B tools/sim_optimizer/tests/test_sim_optimizer.py
   python -B -m unittest discover -s tools/intersect_parser/tests -p "test_converters.py" -v
   python -B tools/sim_mcp/tests/test_sim_mcp.py
   ```
4. Launch the 22-tool MCP Server (`stdio`) or the 3-step Web Workbench (`http://127.0.0.1:8027/`):
   ```bash
   python -B tools/sim_mcp/server.py --transport stdio
   python -m uvicorn workbench_server:app --app-dir tools/sim_mcp --port 8027
   ```
