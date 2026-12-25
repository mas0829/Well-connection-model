param(
    [ValidateSet("stdio", "sse", "streamable-http")]
    [string]$Transport = "stdio",
    [string]$LlmProfile = "deepseek_api"
)

$McpPython = "python"
$WorkerPython = "python"
$ServerScript = Join-Path $PSScriptRoot "server.py"

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:SIM_MCP_WORKER_PYTHON = $WorkerPython
$env:SIM_MCP_LLM_PROFILE = $LlmProfile

& $McpPython -B $ServerScript --transport $Transport --worker-python $WorkerPython --llm-profile $LlmProfile
