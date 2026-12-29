"""Find an ffmpeg-skill checkout/installation. Search order: explicit dir, VIDEO_AGENT_FFMPEG_SKILL_DIR,
~/.claude/skills/ffmpeg-skill, the sibling of this source checkout
(never the current directory: ADR-069)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..discovery import child_env, default_skill_dirs
from .contract_check import CatalogCheck, catalog_check

SUPPORTED_MIN = (0, 8, 4)
# 0.10.0 (2026-09-06): per-tool `doctor --json` usable fields, `contract --json` reencodes_video/reencodes_audio,
# join.py's audio-less multi-clip filtergraph-index fix, no other script changed its media behaviour (CHANGELOG).
# The full real-Skill integration suite (tests/test_integration.py, all Skills, no mocks) passes on 0.10.0, so
# 0.9.x-0.10.x are accepted. Widened to 0.12.3 (2026-09-08): the full real-Skill integration suite was re-run
# against a live 0.12.3 checkout (this session), including every satellite Skill's own real-media tests, with no
# failures traced to ffmpeg-skill itself. Widening this needs a verified integration run, not a silent edit.
# Widened to 2.x (2026-10-29, ADR-048): ffmpeg-skill 1.10 renamed --crf to --quality on the re-encoding tools and
# 2.x refuses --crf there; the adapter now picks the spelling from the installed script's --help. The full
# real-Skill integration suite was re-run against a live 2.20.0 checkout with every satellite Skill at origin/main.
# Widened to 3.x (2026-10-31, ADR-082): 3.0.0 removed Python 3.9 / FFmpeg 5.x and changed cut.py's defaults (edit list
# kept on a single-file stream copy, SDR HEVC re-encodes stay HEVC, --vfr-guard sampled); every catalogued tool, flag,
# positional and switch arity is unchanged, contract_version is 2.0 with the 1.0 shape, and the agent reads only
# `output` from cut.py's result. CI's integration job runs the whole real-Skill suite against ffmpeg-skill main (3.x)
# and against v2.24.1 (the last 2.x).
# Widened to 4.x (2026-11-20, ADR-121): 4.0.0 keeps contract_version 2.0 and every catalogued tool, flag, positional and
# switch arity. Its breaking changes are behaviour the adapter now handles: export normalises a platform preset's loudness
# by default (the agent passes the detected --no-normalize), export exits 1 with kind `verification` on a missed delivery
# property (a QA failure, the file kept), and fit.py --duration needs --method beyond 1.15x (the adapter requires it).
# CI's integration job runs the real-Skill suite against ffmpeg-skill main (4.x) and v3.15.1 (the last 3.x).
SUPPORTED_MAX_EXCLUSIVE = (5, 0, 0)


@dataclass
class FfmpegSkill:
    root: Path
    version: str
    scripts: List[str]

    @property
    def scripts_dir(self) -> Path:
        return self.root / "scripts"

    def script(self, name: str) -> Path:
        return self.scripts_dir / f"{name}.py"

    def version_supported(self) -> bool:
        try:
            v = tuple(int(x) for x in self.version.split(".")[:3])
        except ValueError:
            return False
        return SUPPORTED_MIN <= v < SUPPORTED_MAX_EXCLUSIVE

    def offers_flag(self, name: str, flag: str) -> bool:
        """Whether `<name>.py --help` lists `flag` (capability detection, ADR-048): flags renamed across ffmpeg-skill
        releases are chosen by what the installed checkout actually takes, never by its version number. Read once
        per (checkout, script); an unreadable --help answers False, so callers keep the older spelling."""
        key = (str(self.root), name)
        if key not in _HELP_CACHE:
            try:
                root = Path(self.root).resolve()   # a --help read takes no path from the user: it runs in the checkout (ADR-127)
                out = subprocess.run([sys.executable, str(root / "scripts" / f"{name}.py"), "--help"], capture_output=True, text=True, timeout=60, env=child_env(), cwd=str(root)).stdout
            except (OSError, subprocess.SubprocessError):
                out = ""
            _HELP_CACHE[key] = out
        return re.search(re.escape(flag) + r"(?![\w-])", _HELP_CACHE[key]) is not None

    def catalog_check(self) -> CatalogCheck:
        """ADR-056: the catalog checked against this checkout's `_contract.py --json --static` and `doctor --json` (read once per
        checkout and version). `catalog_check().tool_reason(name)` is why a catalogued tool cannot be used here, or None."""
        return catalog_check(self.root, self.version, self.scripts)


_HELP_CACHE: Dict[Tuple[str, str], str] = {}


def _candidate(p: Path) -> Optional[FfmpegSkill]:
    if not (p / "scripts" / "probe.py").exists():
        return None
    version = "unknown"
    pj = p / "package.json"
    if pj.exists():
        try:
            version = json.loads(pj.read_text(encoding="utf-8")).get("version", "unknown")
        except ValueError:
            pass
    scripts = sorted(x.stem for x in (p / "scripts").glob("*.py") if not x.name.startswith("_"))
    return FfmpegSkill(p.resolve(), version, scripts)


def locate_ffmpeg_skill(explicit: Optional[str] = None, env: Optional[Dict[str, str]] = None) -> Optional[FfmpegSkill]:
    env = os.environ if env is None else env
    authoritative: List[Path] = []
    if explicit:
        authoritative.append(Path(explicit))
    elif env.get("VIDEO_AGENT_FFMPEG_SKILL_DIR"):
        authoritative.append(Path(env["VIDEO_AGENT_FFMPEG_SKILL_DIR"]))
    # An explicit dir or the env var is the caller naming exactly where to look; if that candidate has no
    # checkout there, that is the answer (MISSING), not a cue to go on guessing sibling directories that
    # happen to exist here too -- a bad override must fail loudly, never resolve to some other checkout.
    cands = authoritative or default_skill_dirs("ffmpeg-skill")
    for c in cands:
        found = _candidate(c)
        if found:
            found.catalog_check()   # ADR-056: read the contract at locate time (cached), so every caller sees the same verdict
            return found
    return None
