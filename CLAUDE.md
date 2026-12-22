# video-production-agent

The AI production brain of the Velisa ecosystem: it plans, asks for approval, calls the Skills and checks the result.
Spec: `docs/MASTER_SPEC.md`. Decisions: `docs/decisions.md` (read the ADRs for the area you change).

## Boundaries

- ffmpeg-skill is the media engine. Do not copy or reimplement it, and do not change its repository.
- Never generate arbitrary FFmpeg commands: Project IR -> compiler -> tool adapter.
- When a requirement conflicts with a Skill's real interface, document it and adapt here; change neither side silently.
- Pins (`src/video_agent/skills/pins/`, `src/video_agent/tools/*/contract_*.json`, `integration/siblings.lock.json`) move only
  through the repin workflow.

## Principles

- Preserve original media. Execution after the Project IR is deterministic.
- Keep observed facts, AI inference, user requirements and AI suggestions separate. Make important decisions explainable.
- Use AUTO / CONFIRM / BLOCK. Validate before execution, QA after it. Recovery is finite and safe.
- No secrets in code or logs. Do not claim unfinished features are complete.
- Prefer simple implementations with clean extension points; no oversized Web UI.
- Record an ADR when a decision materially affects the system. Explain the trade-off before an irreversible choice.

## Testing

- Inspect the code and tools before asking for something you can find out.
- Run the tests for what you changed once, and the full suite once at the end. A fix comes with a test that fails without it.
  Run the Evals when planning behaviour changes.
- When rendered output changes, also check it on real media.
- Before `tests/test_integration.py`, check that each `VIDEO_AGENT_*_DIR` checkout is clean, then fetch and fast-forward it to
  `origin/main`. A stale checkout gives false failures.
