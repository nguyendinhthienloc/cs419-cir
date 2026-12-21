# Tooling setup (Claude Code MCP servers and connectors)

Saved 2026-12-21 so the setup can be rebuilt on a new machine. No secrets are stored here: none of these servers needs a key.

## Local MCP servers (user scope, `~/.claude.json` → `mcpServers`)

Restore by merging this into `mcpServers` in `~/.claude.json`, or copy it to a project `.mcp.json`.

```json
{
  "arxiv": {"type": "stdio", "command": "uvx", "args": ["arxiv-mcp-server"], "env": {}},
  "semantic-scholar": {"type": "stdio", "command": "uvx",
    "args": ["--from", "git+https://github.com/akapet00/semantic-scholar-mcp", "semantic-scholar-mcp"], "env": {}},
  "pubmed": {"type": "stdio", "command": "node",
    "args": ["C:\\Users\\Thien Loc\\.mcp\\pubmed\\build\\index.js"], "env": {}},
  "colab-mcp": {"type": "stdio", "command": "colab-mcp", "args": [], "env": {}}
}
```

Prerequisites: `uv` (for `uvx`), Node.js, a local build of the PubMed server at the path above (machine-specific), and the `colab-mcp` executable on `PATH`.
`colab-mcp` drives a Colab runtime through the browser (`open_colab_browser_connection`); the user has to approve the connection.

## claude.ai connectors (account level, not in any local file)

Google Drive, Google Docs and Google Calendar come from the claude.ai account (Settings → Connectors). Reconnect them there; they cannot be restored from a file.
Drive is used for: project root https://drive.google.com/drive/folders/1HevlXMvcuNqs_JJlRdxoGS4PRnDQVJ8X (mounted on Colab as `/content/drive/MyDrive/cs419-cir`, see `docs/HANDOFF.md`).

## Plugins and skills

- `academic-research-skills` (ARS) plugin, installed from the plugin marketplace (`/plugin`).
- `data` plugin (only its skills are used; its Amplitude/BigQuery/Hex/Atlassian servers are not authorised and not needed).
- User skills in `~/.claude/skills/` (e.g. `concise-precise-suffice`, `graphify`).

## Project rules

GPU/Colab rules and project conventions: `CLAUDE.md` (and the copy in `AGENTS.md`).
