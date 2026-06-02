# Local Agent

A local coding/research agent that plugs into the [Zed](https://zed.dev) editor via the
[Agent Client Protocol (ACP)](https://agentclientprotocol.com) and runs your models through
[LM Studio](https://lmstudio.ai)'s OpenAI-compatible API.

It adds the pieces that a bare LM Studio + Zed setup lacks, aimed squarely at long-running
research projects with local models:

- **Context management** — tracks the token budget and automatically compacts older turns into
  a running summary, so long sessions don't hit a wall.
- **Durable memory** — a per-project SQLite store plus a human-readable `JOURNAL.md`, so
  resuming a session (or starting a fresh thread) reloads real state instead of making you
  re-explain everything.
- **Robust tool calling** — validates, repairs, and retries tool calls, and even recovers
  calls that weaker local models print as text, so finicky models still work.
- **Guardrailed tools** — files, shell, sandboxed code execution, local RAG, and web access
  with safety limits.

## Architecture

```mermaid
flowchart LR
  Zed["Zed Agent Panel"] <-->|"ACP (JSON-RPC/stdio)"| Agent
  subgraph Agent["local_agent (Python)"]
    ACP["ACP server"]
    Loop["Agent loop"]
    Ctx["Context manager"]
    Mem["Memory (SQLite + JOURNAL)"]
    Tools["Tools"]
    ACP --> Loop --> Ctx
    Loop --> Mem
    Loop --> Tools
  end
  Agent <-->|"OpenAI /v1"| LM["LM Studio"]
  Tools -.files/terminal.-> Zed
  Tools -.guarded.-> Net["Internet"]
  Tools --> RAG["Local RAG index"]
```

## Requirements

- Python 3.10–3.14
- [LM Studio](https://lmstudio.ai) with a chat model and an embedding model loaded, and the
  local server running (`lms server start`, or the Developer tab).
- [Zed](https://zed.dev)

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[rag,web]"
```

`[rag]` pulls in `numpy` + `pypdf` (document search); `[web]` pulls in `beautifulsoup4`
(web search/fetch). Omit either extra to disable those tools.

Run the test suite to confirm everything is wired up:

```powershell
pip install -e ".[dev]"
pytest -q
```

## Connect it to Zed

Open the command palette (`Ctrl+Shift+P`), run `agent: open settings`, and add an entry under
`agent_servers`, pointing `command` at this project's venv Python:

```json
{
  "agent_servers": {
    "Local Agent": {
      "type": "custom",
      "command": "C:\\Users\\s_sme\\VS_Code_Project\\Local Agent\\.venv\\Scripts\\python.exe",
      "args": ["-m", "local_agent", "--acp"],
      "env": {
        "LMSTUDIO_BASE_URL": "http://localhost:1234/v1",
        "LOCAL_AGENT_MODEL": "qwen2.5-vl-7b-instruct"
      }
    }
  }
}
```

Then start a new thread in the agent panel and pick **Local Agent**. Zed sets the working
directory to your project root automatically.

## Configuration

Copy `config.example.yaml` to `config.yaml` in your project root and edit it (it's gitignored
because it may contain machine-specific paths). Environment variables override the file:

| Variable | Purpose |
| --- | --- |
| `LMSTUDIO_BASE_URL` | LM Studio OpenAI endpoint (default `http://localhost:1234/v1`) |
| `LMSTUDIO_API_KEY` | Ignored by LM Studio; any non-empty value |
| `LOCAL_AGENT_MODEL` | Chat model id as shown in LM Studio |
| `LOCAL_AGENT_EMBEDDING_MODEL` | Embedding model id for RAG |
| `LOCAL_AGENT_CONFIG` | Path to an alternate config file |

Key settings in `config.yaml`: the model's `context_window` (so compaction triggers at the
right time), the tool guardrails (`tools.shell`, `tools.code_exec`), RAG (`tools.rag`), and
the web policy (`tools.web`).

## Tools

| Tool | What it does |
| --- | --- |
| `read_file`, `write_file`, `edit_file`, `list_directory` | File operations via Zed's ACP filesystem (native diffs), confined to the project root |
| `run_shell` | Run a shell command (timeout, output cap, destructive-command denylist) |
| `run_python` | Execute a Python snippet in an isolated subprocess (timeout, output cap) |
| `append_to_journal`, `read_journal` | Durable, cross-session project notes |
| `rag_ingest`, `rag_search` | Index and search local docs (text/markdown/code/PDF) |
| `web_search`, `web_fetch` | DuckDuckGo search and guarded page fetch |

## How the hard parts work

- **Context manager** ([context.py](src/local_agent/agent/context.py)): estimates prompt
  tokens; when usage crosses `trigger_ratio` of the budget (`context_window − response_reserve`),
  it summarizes older messages into an `[earlier conversation summary]` block while keeping the
  system prompt and recent turns verbatim.
- **Memory** ([memory.py](src/local_agent/agent/memory.py)): every message and compaction
  summary is logged to `.local_agent/memory.db`. Reopening a thread restores it (`load_session`);
  a new thread is seeded with the project's latest summary + journal.
- **Robust tool calls** ([tool_calls.py](src/local_agent/llm/tool_calls.py)): JSON repair,
  schema validation with a correction message on failure, and fallback extraction of
  `<tool_call>` / fenced-JSON calls printed into message content.

## Security notes

- The shell and code-execution tools are **guardrails, not a sandbox** — commands run with the
  agent's own privileges. Keep the denylist and Zed's per-tool permission prompts as your real
  gate, and disable these tools in `config.yaml` if you don't want them.
- The web tool blocks requests that resolve to private/loopback addresses (SSRF protection,
  re-checked on every redirect hop), restricts to http/https, and — under the default `ask`
  policy — prompts in Zed before accessing each new domain.
- File tools cannot read or write outside the project root.

## Project layout

```
src/local_agent/
  __main__.py        # --acp entrypoint
  acp_server.py      # ACP lifecycle: initialize/new_session/load_session/prompt
  config.py          # config (yaml + env)
  llm/               # LM Studio client + robust tool-call handling
  agent/             # loop, context manager, memory
  tools/             # files, shell, code_exec, journal, rag, web
  rag/               # embeddings + SQLite/NumPy vector index
tests/               # pytest suite
```
