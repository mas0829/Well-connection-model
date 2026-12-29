# `tools/` — INTERSECT Parsing, Generic `.afi` 3D OPM/JutulDarcy Sector Workbench, MCP Server & Multi-Objective Optimization

This directory complements `pymrst` (1D GPSNet proxy + 2-phase AD solver) with a modular **multi-fidelity 3D simulation, AI/MCP orchestration, Petrel-style LAN Web Workbench, and dual-engine optimization stack**:

| Module | Role | Key Capabilities |
| :--- | :--- | :--- |
| **`tools/intersect_parser/`** | Commercial Binary I/O & Converters | Pure-Python streaming parsers & converters for SLB INTERSECT/ECLIPSE binaries (`.gsg -> .EGRID`, `.X#### <-> .UNRST`, `.h5 -> .UNSMRY`, `.UNALN` streamline allocation, `.INIT` catalogs, well-cell queries, and `pymrst` GPSNet bridge) |
| **`tools/sector_builder/`** | Generic `.afi` 3D Sector Slicing, History Matching & OPM Flow Adapter | Generic `.afi` asset resolver & restart-parent inheritance (`afi_resolver.py`), 3-mode ROI slicing (`wells` / `nearest` / `box`) into standard ECLIPSE/OPM `.DATA` decks with Corey relperm, endpoint scaling & boundary pseudo-wells, lightweight Scenario-A history matching (`history_match.py`: `WOPR/WWPR/WBHP/WBP9` + optional PLT orthogonal `WPIMULT` calibration), WSL2 `OPM Flow` MPI execution, and **6 whitelist 3D measure templates** (`reperf`, `water_shutoff`, `sidetrack`, **`acidizing`**, `injection_adjust`, `new_well`) with `ACTIONX` scheduling |
| **`tools/sim_optimizer/`** | Dual-Engine Optimizer, JutulDarcy Adjoint & Auto-Heal | Unified `SolverAdapter` (`OpmFlowAdapter`, `PymrstGpsnetAdapter`, and **live WSL2 `JutulDarcy.jl` 3D forward + reverse-mode adjoint sensitivity engine** via `jutul_runner.jl` with automatic binary `.EGRID -> ASCII GRDECL` conversion), crash-safe detached OS-process `BackgroundJobManager`, `.PRT` fault diagnoser & auto-healer, Gaussian RBF + Ridge surrogate-assisted Pareto optimizer, and Human-Gate 2 full-field INTERSECT patch exporter |
| **`tools/sim_mcp/`** | Resident Cache, 22-Tool MCP Server & Petrel-Style 6-Step LAN Workbench | Persistent resident index cache, whitelist safe deck editor (`dry_run=True` default), `trace.jsonl` + `human_gate` audit ledger, OpenAI-compatible `ModelGateway` with `.env` hot-reload (DeepSeek Tool-Calling / Ollama / vLLM), 22-tool official `FastMCP` server, NL orchestrator, grounded report synthesizer, and standalone **6-step offline Petrel-style LAN Web Workbench** (`workbench_engine.py`, `workbench_v6_ext.py`, `workbench_server.py`, `workbench_static/*`, `start_workbench.ps1`) featuring real 2D tri-axis / 3D Chair-Cut grid rendering, FIFO single-queue sandbox compaction, multi-sector hot-switching, cross-workbench URL handoff (`?from=screening&...`), and feedback CSV ledger |

---

## Quick Start (Zero Proprietary Data Required)

1. Copy `tools/.env.example` (or `tools/sim_mcp/.env.example`) to `tools/sim_mcp/.env` (optional; set `DEEPSEEK_API_KEY` or local Ollama URL for live Step 06 AI Tool-Calling, and `RES_SIM_CASE_DIR` if connecting your own INTERSECT case — **never commit `.env`**).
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
   python -B -m unittest discover -s tools/sim_mcp/tests -p "test_workbench.py" -v
   ```
4. Launch the 22-tool MCP Server (`stdio`) or the 6-step LAN Web Workbench (`http://127.0.0.1:8027/`):
   ```bash
   python -B tools/sim_mcp/server.py --transport stdio
   python -m uvicorn workbench_server:app --app-dir tools/sim_mcp --port 8027
   ```
   On Windows LANs, you can also run `powershell -ExecutionPolicy Bypass -File tools/sim_mcp/start_workbench.ps1`.
