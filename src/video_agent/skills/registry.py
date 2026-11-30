"""Skill registry: what the system knows how to do, independent of what is installed (Capability) and
of what executes it (Tool). The registry is a plain contract, not a plugin system: every production skill is declared here with its
tool candidates (in declared order, no ranking, no fallback) and the capabilities it needs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .contract import SkillPackage, ToolSpec
from .capabilities import CAPABILITY_SKILLS, tool_for_skill

# Skills whose phase is above this are declared for the roadmap only: they are never selectable and never "available".
IMPLEMENTED_PHASE = 1

# docs/CAPABILITY_MODEL.md's "Capability collision policy", Tier 2 (OS-level default): the package each currently-declared
# multi-candidate skill resolved to before Tiers 1-3 existed (its first-declared tools[] candidate). Named explicitly here,
# in the open, instead of left as an accident of declaration order -- this is the "silent default this OS replaces with an
# explicit, provenance-recorded choice" the roadmap's Phase 3 names. A workspace `providers.json` (skills/providers.py)
# overrides these per skill; a `--set provider.<skill>=<package>` requirement overrides both (Tier 1, always wins).
DEFAULT_PROVIDERS: Dict[str, str] = {
    "media_probe": "ffmpeg-skill",
    "silence_analysis": "ffmpeg-skill",
    "loudness_analysis": "ffmpeg-skill",
    "silence_cleanup": "ffmpeg-skill",
}


@dataclass
class SkillSpec:
    name: str
    version: str
    description: str
    inputs: Dict[str, str]
    outputs: Dict[str, str]
    required_capabilities: List[str]
    risk_level: str                 # LOW | MEDIUM | HIGH
    deterministic: bool
    approval: str                   # default approval: AUTO | CONFIRM | BLOCK
    tools: List[str]                # ordered candidates, e.g. ["ffmpeg-skill/cut"]
    phase: int = 1

    @property
    def implemented(self) -> bool:
        return self.phase <= IMPLEMENTED_PHASE

    def to_dict(self) -> Dict[str, Any]:
        d = self.__dict__.copy()
        d["implemented"] = self.implemented
        return d


class SkillRegistry:
    """Discovers, records and lists production skills (SkillSpec) and Skill packages (SkillPackage) and selects a tool per
    skill for the current environment. It never makes a production decision (that is agent/decision.py)."""

    def __init__(self) -> None:
        self._skills: Dict[str, SkillSpec] = {}
        self._packages: Dict[str, SkillPackage] = {}

    def register(self, spec: SkillSpec) -> None:
        self._skills[spec.name] = spec

    # ---- Skill packages (ecosystem contract)
    def register_package(self, pkg: SkillPackage) -> None:
        """Record a Skill package (identity + tool contract). Re-registering the same skill_id replaces it (e.g. once an
        adapter has detected the installed version). A package that violates the contract is refused."""
        errs = pkg.validate()
        if errs:
            raise ValueError("invalid skill package: " + "; ".join(errs))
        self._packages[pkg.skill_id] = pkg

    def packages(self) -> List[SkillPackage]:
        return [self._packages[k] for k in sorted(self._packages)]

    def package(self, skill_id: str) -> Optional[SkillPackage]:
        return self._packages.get(skill_id)

    def tool(self, tool_id: str) -> Optional[ToolSpec]:
        """ToolSpec for a tool id, from the package owning its prefix; None if no registered package declares it."""
        pkg = self._packages.get(tool_id.split("/", 1)[0])
        return pkg.tool(tool_id) if pkg else None

    def unknown_tool_candidates(self) -> List[str]:
        """Tool candidates cited by *implemented* production skills that no registered package declares (skill/tool
        confusion check). Declared future skills may cite tools that are not catalogued yet; they are never selectable."""
        return sorted({f"{sp.name}: {t}" for sp in self.all() if sp.implemented for t in sp.tools if self.tool(t) is None})

    def package_availability(self, caps: Dict[str, Any], supports: Callable[[str], bool], versions: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """Per package: implemented (an adapter for it exists in this codebase, i.e. it was registered), available (an adapter
        is registered with the router for its tools and its capabilities are present), and which tools are usable now."""
        rows = []
        for pkg in self.packages():
            missing = [c for c in pkg.capabilities if getattr(caps.get(c), "status", "MISSING") not in ("AVAILABLE", "DEGRADED")]
            usable = [t.tool_id for t in pkg.tools if supports(t.tool_id) and not self.tool_missing_capabilities(t.tool_id, caps)]
            available = not missing and bool(usable)
            reason = "ok" if available else ("required capability missing: " + ", ".join(missing) if missing else "no registered adapter supports its tools")
            rows.append({"skill_id": pkg.skill_id, "name": pkg.name, "version": (versions or {}).get(pkg.skill_id) or pkg.version or "-", "repository": pkg.repository,
                         "role": pkg.role, "implemented": True, "available": available, "reason": reason, "tools": pkg.tool_ids(), "usable_tools": usable,
                         "used_by": sorted(sp.name for sp in self.all() if any(t.startswith(pkg.skill_id + "/") for t in sp.tools))})
        return rows

    def get(self, name: str) -> SkillSpec:
        return self._skills[name]

    def capability(self, name: str) -> Optional[str]:
        """ADR-118: the capability id a registered production skill's tool is read from (skills/capabilities.py), None when the
        SkillSpec is still hand-wired."""
        return CAPABILITY_SKILLS.get(name) if name in self._skills else None

    def names(self) -> List[str]:
        return sorted(self._skills)

    def all(self) -> List[SkillSpec]:
        return [self._skills[n] for n in self.names()]

    def missing_capabilities(self, name: str, caps: Dict[str, Any]) -> List[str]:
        spec = self.get(name)
        return [c for c in spec.required_capabilities if getattr(caps.get(c), "status", "MISSING") not in ("AVAILABLE", "DEGRADED")]

    def select_tool(self, name: str, caps: Dict[str, Any], supports: Callable[[str], bool],
                    explicit: Optional[str] = None, default: Optional[str] = None) -> Tuple[Optional[str], str]:
        """Skill → Capability check → the tool candidate this environment supports. Returns (tool id, reason).
        Declared-but-unimplemented skills are never selected.

        When more than one candidate is usable here (a real Provider collision, docs/CAPABILITY_MODEL.md's
        "Capability collision policy"), the OS never picks silently -- it applies, in order: (1) `explicit`
        (Tier 1, a Plan-time `provider.<skill>=<package>` choice -- always wins if the package it names is
        actually usable here), (2) `default` (Tier 2, a resolved default-provider policy -- OS-level baked-in,
        overridable per workspace by `providers.json`; see skills/providers.py), (3) refusal (Tier 3 -- more
        than one Provider is AVAILABLE and neither of the above resolved it, so this fails loudly rather than
        guessing). A skill with zero or one usable candidate has nothing to choose: neither tier is consulted."""
        spec = self.get(name)
        if not spec.implemented:
            return None, f"skill {name} is declared for phase {spec.phase} and not implemented"
        missing = self.missing_capabilities(name, caps)
        if missing:
            return None, "required capability missing: " + ", ".join(_with_reason(c, caps) for c in missing)
        candidates: List[str] = []
        blocked: List[str] = []
        for tool in spec.tools:
            if not supports(tool):
                continue
            tool_missing = self.tool_missing_capabilities(tool, caps)
            if tool_missing:   # the package / tool contract names capabilities this environment lacks: never executed on a guess
                blocked.append(f"{tool} (missing {', '.join(_with_reason(c, caps) for c in tool_missing)})")
                continue
            candidates.append(tool)
        if not candidates:
            if blocked:
                return None, "required capability missing for " + "; ".join(blocked)
            return None, "no registered adapter supports any of: " + ", ".join(spec.tools)
        if len(candidates) == 1:
            return candidates[0], "ok"
        if explicit is not None:
            picked = next((t for t in candidates if t.split("/", 1)[0] == explicit), None)
            if picked:
                return picked, "ok (explicit provider)"
            known = sorted({t.split("/", 1)[0] for t in candidates})
            return None, f"explicit provider {explicit!r} for skill {name} is not among the available providers ({', '.join(known)})"
        if default is not None:
            picked = next((t for t in candidates if t.split("/", 1)[0] == default), None)
            if picked:
                return picked, "ok (default provider)"
        builtin = DEFAULT_PROVIDERS.get(name)   # unset default=: the same choice a caller that resolves default_providers() would reach anyway
        if builtin is not None:
            picked = next((t for t in candidates if t.split("/", 1)[0] == builtin), None)
            if picked:
                return picked, "ok"
        packages = sorted({t.split("/", 1)[0] for t in candidates})
        return None, (f"{len(candidates)} providers available for skill {name} ({', '.join(packages)}) and none was chosen; "
                      f"pin one with --set provider.{name}=<package>, or set a workspace providers.json default")

    def tool_missing_capabilities(self, tool_id: str, caps: Dict[str, Any]) -> List[str]:
        """Capabilities the tool's package declares (its runtime requirements, e.g. ffmpeg-skill / video-editing) that are not
        AVAILABLE / DEGRADED here, plus ToolSpec.required_capabilities the resolver knows about (present in `caps`) but reports
        missing. Names the resolver does not resolve at all are left to the package's own doctor (which the package-level
        capability reflects); they are never guessed as present or absent here. A tool no registered package declares has
        no contract to check (the validator reports that case separately)."""
        pkg = self._packages.get(tool_id.split("/", 1)[0])
        spec = pkg.tool(tool_id) if pkg else None
        if pkg is None or spec is None:
            return []
        missing = [c for c in pkg.capabilities if getattr(caps.get(c), "status", "MISSING") not in ("AVAILABLE", "DEGRADED")]
        missing += [c for c in spec.required_capabilities if c not in pkg.capabilities and c in caps and getattr(caps.get(c), "status", "MISSING") not in ("AVAILABLE", "DEGRADED")]
        return missing

    def resolve_tools(self, caps: Dict[str, Any], supports: Callable[[str], bool],
                      explicit: Optional[Dict[str, str]] = None, default: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """skill name → selected tool id, for every skill that is selectable in this environment. `explicit` / `default`:
        per-skill provider choices (Tiers 1/2 of the collision policy; see select_tool)."""
        out: Dict[str, str] = {}
        for spec in self.all():
            tool, _ = self.select_tool(spec.name, caps, supports, explicit=(explicit or {}).get(spec.name), default=(default or {}).get(spec.name))
            if tool:
                out[spec.name] = tool
        return out

    def availability(self, caps: Dict[str, Any], supports: Callable[[str], bool],
                     explicit: Optional[Dict[str, str]] = None, default: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """Human/machine listing: AVAILABLE (tool selected) / UNAVAILABLE (capability or adapter missing, or an
        unresolved Provider collision -- Tier 3 refusal) / NOT_IMPLEMENTED (declared for a later phase).
        DECLARED == NOT_IMPLEMENTED; IMPLEMENTED == `implemented`; AVAILABLE == status."""
        rows = []
        for spec in self.all():
            tool, reason = self.select_tool(spec.name, caps, supports, explicit=(explicit or {}).get(spec.name), default=(default or {}).get(spec.name))
            status = "AVAILABLE" if tool else ("NOT_IMPLEMENTED" if not spec.implemented else "UNAVAILABLE")
            rows.append({"skill": spec.name, "version": spec.version, "phase": spec.phase, "status": status, "tool": tool, "reason": reason,
                         "implemented": spec.implemented, "packages": sorted({t.split("/", 1)[0] for t in spec.tools}),
                         "required_capabilities": spec.required_capabilities, "risk": spec.risk_level, "approval": spec.approval})
        return rows


def _with_reason(cap: str, caps: Dict[str, Any]) -> str:
    """A missing capability as the selection reason names it: with the resolver's evidence["reason"] when it recorded one
    (ADR-056: the ffmpeg-skill contract's word on why that one tool cannot be used), so a handoff says which flag broke."""
    reason = (getattr(caps.get(cap), "evidence", None) or {}).get("reason")
    return f"{cap}: {reason}" if reason else cap


def _pinned(skill: str) -> List[str]:
    """ADR-118: the tool candidate of a capability-backed production skill, read from the pinned contract that provides its capability
    (skills/capabilities.py: CAPABILITY_SKILLS). CapabilityNotProvided, naming the pins read, when no pinned Skill provides it."""
    return [tool_for_skill(skill)]


def _job(name: str, desc: str, inputs: Dict[str, str], outputs: Dict[str, str], package: str, tool: str, risk: str, approval: str = "CONFIRM",
         deterministic: bool = True) -> SkillSpec:
    return SkillSpec(name, "0.1", desc, inputs, outputs, [package], risk, deterministic, approval, [f"{package}/{tool}"], phase=2)


# ADR-057: one phase-2 SkillSpec per ecosystem job no adapter here runs; its package is the job's owner in ecosystem.json
# (skills/ecosystem.py). Disc authoring is one job, `disc_author` (oncemore; ADR-115): the four kit jobs named tool ids their packages do not have. ADR-066: `media_ingest` (ingest) left this
# list when its adapter landed: it is the implemented `media_offload` below (roadmap step 9, one job per PR as each adapter ships). ADR-073:
# `voice_enhancement` (voice-enhance) left it the same way: the implemented voice_isolate / voice_dereverb / voice_bleed_reduce below. ADR-086:
# `speaker_diarization` (diarization) too: the implemented measurement of the same name below (analysis kind speaker_turns). ADR-087:
# `platform_publish` (publish) left it the same way: the implemented `publish_upload` below. ADR-091:
# `slide_sync` (slide-sync) too: the implemented measurement of the same name below (analysis kind slide_timeline). ADR-092: `sound_design`
# (sound-design) too: its music bed is the implemented bgm_library / bgm_generate below (its sfx-cues is the YouTube pass's `sfx_cues`, ADR-177; generate-sfx is not wired). ADR-093:
# `measured_motion_graphics` (remotion-ffmpeg-skill) too: the implemented `measured_motion` below. ADR-095: `document_verification` (artifacts-skill)
# too: the implemented `document_verify` below.
ECOSYSTEM_JOB_SKILLS: Tuple[SkillSpec, ...] = (
    # ADR-085: dubbing itself (DUB) is the implemented `speech_dub` below; narration (NARRATE) and audio description (AUDIO_DESCRIPTION) stay handoffs
    _job("dubbing", "AI narration (TTS) and audio description in the programme's gaps (cloning a voice needs its owner's consent); dubbing the dialogue is speech_dub",
         {"asset": "video", "script": "text"}, {"artifact": "INTERMEDIATE"}, "dubbing", "narrate", "HIGH", deterministic=False),
    # ADR-090 addendum 1: `visual_detection` (detection/detect, a tool id detection-skill does not have) left this list: text is the implemented
    # text_detection, faces face_tracks (ADR-090); objects are not wired
    # ADR-077: imagemagick-skill's package id is its own `skill.id` (imagemagick-skill), the prefix of its provides[].tool_id; the overlay
    # preparation is implemented (image_strip / image_prepare / image_pad below), editing a still as a deliverable of its own is not
    # ADR-115: the Skill has no `edit` tool; the job names the five tools of its description (imagemagick-skill's provides[].tool_id)
    SkillSpec("still_image_edit", "0.1", "Still-image editing with ImageMagick (resize, crop, convert, optimise, strip metadata), original never overwritten",
              {"image": "png|jpg|heic|webp"}, {"artifact": "image"}, ["imagemagick-skill"], "LOW", True, "CONFIRM",
              [f"imagemagick-skill/{t}" for t in ("resize", "crop", "convert", "optimize", "strip")], phase=2),
    # ADR-080: the Skill's own skill_id and provides[].tool_id from a pinned contract (skills/handoff_contracts.py); still a handoff, CONFIRM
    _job("render_3d", "Render a 3D model with headless Blender (still, turntable or 4-view sheet; with alpha for compositing) as a B-roll asset for ffmpeg-skill/overlay",
         {"model": "glb|gltf|fbx|obj|stl|usd|usdz|ply|abc|blend"}, {"artifact": "image|video"}, "blender-skill", "render", "MEDIUM"),
    # ADR-153: `html_scene_render` (hyperframes-skill/render) left this list when its adapter ran a whole production: the implemented skill of the same name below
    # ADR-094: the disc authoring app (oncemore roadmap step 3). Handoff only: oncemore's own project (titles, menus, chapters) and its build /
    # iso / burn are the user's to run with oncemore; nothing here executes it (no adapter, no execution path)
    _job("disc_author", "Author a DVD-Video or Blu-ray disc with menus, chapters and subtitles from finished videos, as a disc folder or .iso (oncemore, Mac app over a CLI and MCP server)",
         {"assets": "video[]"}, {"artifact": "VIDEO_TS|BDMV|iso"}, "oncemore", "build", "MEDIUM"),
)


def default_registry() -> SkillRegistry:
    r = SkillRegistry()
    r.register(SkillSpec("media_probe", "1.0", "Inspect media (duration, codecs, fps, HDR, audio)", {"asset": "media"}, {"observation": "probe"},
                         ["ffmpeg", "ffprobe"], "LOW", True, "AUTO", ["ffmpeg-skill/probe", "media-analysis/probe"]))
    r.register(SkillSpec("silence_analysis", "1.0", "Detect silences (list only)", {"asset": "media"}, {"events": "AUDIO_SILENCE"},
                         ["ffmpeg"], "LOW", True, "AUTO", ["ffmpeg-skill/silence", "media-analysis/silence"]))
    r.register(SkillSpec("loudness_analysis", "1.0", "Measure integrated loudness / true peak", {"asset": "media"}, {"observation": "loudness"},
                         ["ffmpeg", "filter:loudnorm"], "LOW", True, "AUTO", ["ffmpeg-skill/loudness", "media-analysis/loudness"]))
    r.register(SkillSpec("silence_cleanup", "1.0", "Trim technical leading/trailing silence", {"asset": "video|audio", "keep": "ranges"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "encoder:libx264"], "LOW", True, "AUTO", ["ffmpeg-skill/cut", "video-editing/cut"]))   # candidates in declared order; video-editing/cut (ADR-028) is selectable when its package is available
    r.register(SkillSpec("loudness_normalization", "1.0", "Two-pass EBU R128 normalisation", {"asset": "video|audio", "target_lufs": "float"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "filter:loudnorm"], "LOW", True, "AUTO", ["ffmpeg-skill/loudness"]))
    r.register(SkillSpec("delivery_export", "1.0", "Encode a delivery target with a platform preset", {"asset": "video", "preset": "str"}, {"artifact": "delivery"},
                         ["ffmpeg", "ffmpeg-skill", "encoder:libx264"], "LOW", True, "AUTO", ["ffmpeg-skill/export"]))
    # ADR-137: container chapters on the exported deliverable (ffmpeg-skill metadata --chapters, streams copied); chapters from the transcript, CONFIRM
    r.register(SkillSpec("container_chapters", "1.0", "Write chapter markers into a delivered video's container (MP4 / MOV / MKV / WebM), streams copied",
                         {"artifact": "delivery", "chapters": "chapter_list"}, {"metadata": "chapters"}, ["ffmpeg", "ffmpeg-skill"], "LOW", True, "CONFIRM", ["ffmpeg-skill/metadata"]))
    r.register(SkillSpec("delivery_check", "1.0", "Platform compliance check", {"artifact": "delivery", "platform": "str"}, {"qa": "delivery"},
                         ["ffmpeg", "ffmpeg-skill"], "LOW", True, "AUTO", ["ffmpeg-skill/check"]))
    # editing operations only video-editing-skill provides (ADR-029): explicit requirement → Decision (CONFIRM by default) → plan step
    r.register(SkillSpec("video_concat", "1.0", "Join two or more (trimmed) inputs into one programme, in the given order", {"assets": "video[]"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM", ["video-editing/concat"]))
    r.register(SkillSpec("video_speed", "1.0", "Change playback speed by a factor", {"asset": "video", "factor": "float"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM", ["video-editing/speed"]))
    r.register(SkillSpec("video_resize", "1.0", "Scale to a width (aspect kept)", {"asset": "video", "width": "int"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "LOW", True, "CONFIRM", ["video-editing/resize"]))
    r.register(SkillSpec("video_fit", "1.0", "Letterbox / pillarbox into an aspect ratio (no picture lost)", {"asset": "video", "aspect": "W:H"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "LOW", True, "CONFIRM", ["video-editing/fit"]))
    r.register(SkillSpec("video_fill", "1.0", "Crop into an aspect ratio (picture lost at the edges)", {"asset": "video", "aspect": "W:H"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM", ["video-editing/fill"]))
    r.register(SkillSpec("video_overlay", "1.0", "Composite a PNG / JPEG image over the picture", {"asset": "video", "image": "png|jpg"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM", ["video-editing/overlay"]))
    # video-editing-skill's own TRIM (one start/end range, distinct from silence_cleanup's multi-range CUT): declared for the roadmap
    # only until ADR-062, which wires it -- `edit.trim` (an explicit in / out range) → Decision → the asset's one video.trim, executed
    # by video-editing/trim when one kept range remains (internal pauses removed inside it keep the multi-range silence_cleanup cut)
    r.register(SkillSpec("video_trim", "1.0", "Trim to an explicit start/end time range", {"asset": "video", "keep": "ranges"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM", ["video-editing/trim"]))
    # ADR-141: video-editing-skill FREEZE / REVERSE (0.4.0), asked for by edit.freeze / edit.reverse only
    r.register(SkillSpec("video_reverse", "1.0", "Play the picture and its sound backwards (frame size and duration kept)", {"asset": "video"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM", ["video-editing/reverse"]))
    r.register(SkillSpec("video_freeze", "1.0", "Hold one frame for a number of seconds (at a time, or the last frame at the end); the sound is silent during the hold",
                         {"asset": "video", "hold": "float", "at": "float"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM",
                         ["video-editing/freeze"]))
    # ADR-062: video-editing-skill ROTATE (0.3.0): a clockwise turn (90 / 180 / 270) and / or a mirror
    r.register(SkillSpec("video_rotate", "1.0", "Rotate clockwise by 90 / 180 / 270 degrees and / or mirror (no scaling, no crop)", {"asset": "video", "degrees": "int", "flip": "h|v"},
                         {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffmpeg-skill", "video-editing"], "LOW", True, "CONFIRM", ["video-editing/rotate"]))
    # ADR-099: video-editing-skill 0.5.0 -- PUNCH_IN (a zoom on the user's box for a time range), CONDENSE (the asset's trim when the user approved cut
    # proposals) and CUT with a precision the user asked for (auto; smart, ADR-106) or the segment cache. The last two run the asset's one video.trim
    r.register(SkillSpec("video_punch_in", "1.0", "Zoom in on a subject box for a time range (hard cut in and out; frame size kept)",
                         {"asset": "video", "start": "float", "end": "float", "scale": "float", "subject": "box"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM", ["video-editing/punch_in"]))
    r.register(SkillSpec("video_condense", "1.0", "Cut the approved proposals (retakes, silences, static spans) and keep the rest", {"asset": "video", "keep": "ranges"},
                         {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM", ["video-editing/condense"]))
    r.register(SkillSpec("video_cut", "1.0", "Cut keep ranges with the requested precision (auto: stream copy where it lands within 0.2 s; smart: frame-accurate, only the partial GOPs re-encoded) or the segment cache",
                         {"asset": "video", "keep": "ranges"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffmpeg-skill", "video-editing"], "LOW", True, "AUTO", ["video-editing/cut"]))
    # ADR-070: video-editing-skill IMAGE_INSERT (0.4.0, #21): a still (title card, end slate) → a silent clip at the picture's frame / rate;
    # the plan joins it before / after the finished picture with a video_concat step (video-editing/concat) on the same subject
    r.register(SkillSpec("video_image_insert", "1.0", "Turn a PNG / JPEG still into a silent clip of a set duration, joined before / after the picture",
                         {"asset": "video", "image": "png|jpg", "duration": "float"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True,
                         "CONFIRM", ["video-editing/image_insert"]))
    # audio production operations only audio-production-skill provides (ADR-030): the audio path of an asset (explicit `audio.production`);
    # each skill needs the Skill's own per-operation capability (from its doctor) besides the package capability
    for name, typ, desc, inputs, risk in (
        ("audio_cut", "CUT", "Remove explicit source ranges from the audio (silence decisions)", {"asset": "audio", "remove": "ranges"}, "LOW"),
        ("audio_normalize", "NORMALIZE", "Two-pass EBU R128 normalisation of the audio (target / true peak from policy)", {"asset": "audio", "target_lufs": "float"}, "LOW"),
        ("audio_gain", "GAIN", "Fixed gain in dB", {"asset": "audio", "gain_db": "float"}, "LOW"),
        ("audio_mono", "MONO", "Stereo → mono down-mix", {"asset": "audio"}, "MEDIUM"),
        ("audio_stereo", "STEREO", "Mono → stereo (duplicated)", {"asset": "audio"}, "LOW"),
        ("audio_downmix", "DOWNMIX", "5.1 / 7.1 → stereo down-mix", {"asset": "audio"}, "MEDIUM"),
        ("audio_fade_in", "FADE_IN", "Linear fade in", {"asset": "audio", "duration": "float"}, "LOW"),
        ("audio_fade_out", "FADE_OUT", "Linear fade out", {"asset": "audio", "duration": "float"}, "LOW"),
        ("audio_concat", "CONCAT", "Join two or more audio subjects in order (optional crossfade)", {"assets": "audio[]"}, "MEDIUM"),
        # ADR-063: what the pinned contract (0.4.2) already offers and nothing planned before
        ("audio_mix", "MIX", "Sum 2..8 audio inputs (per-input gain / mute); the first input sets the length", {"assets": "audio[]", "levels": "list"}, "MEDIUM"),
        # ADR-177: audio-production 1.6.0's MIX_AT: each input at a start time on the programme's timeline (the effects of a sound-design cue sheet)
        ("audio_mix_at", "MIX_AT", "Sum the programme with effects placed at start times (a sound-design cue sheet's cues); input 0 sets the length", {"asset": "video|audio", "cue_sheet": "sfx-cues@1"}, "MEDIUM"),
        ("audio_noise_reduction", "NOISE_REDUCTION", "FFT noise reduction (strength in dB)", {"asset": "audio", "strength_db": "float"}, "MEDIUM"),
        # ADR-068: audio-production 0.4.3's speech clean-up preset (ffmpeg-skill/audio --voice <level>)
        ("audio_voice_cleanup", "VOICE_CLEANUP", "Speech clean-up preset (light | medium | strong: highpass, de-esser, FFT denoise, compression, limiter)", {"asset": "audio", "level": "light|medium|strong"}, "MEDIUM"),
        ("audio_dynamics", "DYNAMICS", "Gate → compressor → limiter (typed stage parameters)", {"asset": "audio", "stages": "object"}, "MEDIUM"),
        # ADR-072: audio-production 0.4.6's filler removal at caller-supplied word timings (the transcript's word timestamps)
        ("audio_filler_remove", "FILLER_REMOVE", "Remove filler words at the transcript's word timings, matched against a chosen lexicon (ja / en presets, own words)",
         {"asset": "audio", "words": "transcript word timings", "lexicon": "object"}, "MEDIUM"),
    ):
        r.register(SkillSpec(name, "1.0", desc, inputs, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffprobe", "ffmpeg-skill", "audio-production", f"audio-production:{typ}"],
                             risk, True, "CONFIRM", ["audio-production/run"]))
    # ADR-054: the programme audio of a take assembly (crossfaded joins, built by audio-production) replaces the hard-cut audio of the
    # assembled picture. ffmpeg-skill/audio --replace stream-copies the video and conforms the new audio to the video's duration.
    r.register(SkillSpec("audio_mux", "1.0", "Replace a video's audio with a programme audio track (video stream-copied, audio conformed to the video duration)",
                         {"asset": "video", "audio": "audio"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffprobe", "ffmpeg-skill", "encoder:aac"], "LOW", True, "AUTO", ["ffmpeg-skill/audio"]))
    # ADR-134: the microphones of a clip. One microphone as a mono WAV at the clip's rate (a channel of the clip's audio, or its own file), the
    # gain-sharing automix of the floor microphones (audio-production 1.5.0 AUTOMIX) and the interpreters' language tracks (MIX_TRACKS with languages)
    r.register(SkillSpec("mic_extract", "1.0", "One microphone of a clip as a mono WAV at the clip's sample rate (a channel of its audio, or the microphone's own file)",
                         {"asset": "video|audio", "channel": "int"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffprobe", "ffmpeg-skill"], "LOW", True, "AUTO", ["ffmpeg-skill/audio"]))
    for name, typ, desc, inputs in (
        ("audio_automix", "AUTOMIX", "Gain-sharing automatic mix of 2..8 microphones (shared gains sum to 0 dB; window / gain-rate limit given, no default)",
         {"assets": "audio[]", "window_ms": "float", "max_gain_rate_db_per_s": "float"}),
        ("audio_mix_tracks", "MIX_TRACKS", "The floor under each interpreter, one language-tagged track per language (MKV)", {"assets": "audio[]", "languages": "list"}),
    ):
        r.register(SkillSpec(name, "1.0", desc, inputs, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffprobe", "ffmpeg-skill", "audio-production", f"audio-production:{typ}"],
                             "MEDIUM", True, "CONFIRM", ["audio-production/run"]))
    r.register(SkillSpec("visual_inspection", "1.0", "Contact sheet for human/AI review", {"artifact": "video"}, {"artifact": "THUMBNAIL"},
                         ["ffmpeg", "ffmpeg-skill"], "LOW", True, "AUTO", ["ffmpeg-skill/look"]))
    # measurement skills only media-analysis-skill provides (external observation Skill; tool ids from its contract)
    for name, kind, tool, caps, desc in (
        ("stream_layout_analysis", "stream_layout", "media-analysis/streams", ["ffprobe", "media-analysis"], "Every stream: index, type, codec, language, dimensions, rate, channels"),
        ("video_format_analysis", "video_format", "media-analysis/video", ["ffprobe", "media-analysis"], "Resolution, fps, pixel format, colour, SAR / DAR, CFR / VFR"),
        ("audio_format_analysis", "audio_format", "media-analysis/audio", ["ffprobe", "media-analysis"], "Sample rate, channels, layout, codec, sample format, bitrate"),
        ("duration_analysis", "duration", "media-analysis/timing", ["ffprobe", "media-analysis"], "Container / stream durations and start times"),
        ("integrity_analysis", "integrity", "media-analysis/integrity", ["ffmpeg", "ffprobe", "media-analysis"], "Full decode error count, frame counts, timestamp monotonicity (PASS / WARN / FAIL)"),
        ("scene_analysis", "scene_detection", "media-analysis/scenes", ["ffmpeg", "ffprobe", "media-analysis"], "Visual cuts with score (not semantic scenes)"),
        ("timing_analysis", "timing", "media-analysis/timing", ["ffprobe", "media-analysis"], "Packet timestamps, gaps, A/V duration mismatch"),
        # ADR-103: media-analysis-skill 0.1.13's editing-style profile (its contract names filter:edgedetect for the burned-in subtitle probe)
        ("edit_style_analysis", "edit_style", "media-analysis/style", ["ffmpeg", "ffprobe", "media-analysis", "filter:scdet", "filter:edgedetect"],
         "Editing-style profile: cut rate, shot lengths, subtitle frequency / coverage / position, loudness, silence share"),
        # ADR-138: highlight signals (media-analysis-skill 0.1.18+), measured for a set of vertical clips
        ("highlight_analysis", "highlight_signals", "media-analysis/signals", ["ffmpeg", "ffprobe", "media-analysis", "filter:astats", "filter:scdet"],
         "Highlight signals, measured not judged: speech-energy peaks, speaking-rate changes, screen-change bursts as scored time ranges"),
        # ADR-103 addendum 1 (roadmap step 33): speech regions from a voice-activity model (media-analysis owns 発話区間; its optional extra `vad`)
        ("speech_region_analysis", "speech_regions", "media-analysis/vad", ["ffmpeg", "ffprobe", "media-analysis"],
         "Speech regions of one audio stream from a voice-activity model: time ranges with probability, speech share, longest pause"),
    ):
        r.register(SkillSpec(name, "1.0", desc, {"asset": "media"}, {"observation": kind}, caps, "LOW", True, "AUTO", [tool]))
    # speech recognition (transcription-skill, external Skill; recognition only: no speaker identity, no interpretation)
    r.register(SkillSpec("speech_transcription", "1.0", "Speech → timestamped Transcript (segments, language, optional word timestamps); recognition only",
                         {"asset": "media"}, {"observation": "transcript", "events": "SPEECH"}, ["ffmpeg", "ffprobe", "transcription"], "LOW", True, "AUTO", ["transcription/transcribe"]))
    # phrase search (roadmap step 33, ADR-107 addendum 15): transcription-skill 0.12.0's find over the transcript measured for the same asset
    r.register(SkillSpec("transcript_search", "1.0", "Every timed hit of a phrase in a measured transcript (start / end, segment ids, word indices, speaker id); read-only query",
                         {"transcript": "transcript", "phrase": "str"}, {"observation": "transcript_hits"}, ["transcription"], "LOW", True, "AUTO", ["transcription/find"]))
    # who spoke when (ADR-086, replacing ADR-057's phase-2 declaration of the same name): diarization-skill's anonymous exclusive speaker turns,
    # a measurement (analysis kind speaker_turns) that needs the package and its own DIARIZE readiness (`diarization:DIARIZE`, from its
    # doctor: pyannote.audio, torch and the local pipeline directory). Never a name; nothing is decided from it here.
    r.register(SkillSpec("speaker_diarization", "1.0", "Who spoke when: anonymous exclusive speaker turns (SPEAKER_nn) of a recording, overlapping speech kept apart; measurement only",
                         {"asset": "media"}, {"observation": "speaker_turns", "events": "SPEAKER"}, ["diarization", "diarization:DIARIZE"], "LOW", False, "AUTO", _pinned("speaker_diarization")))
    # multi-source sync measurement (ADR-035): the offset / drift of a recording relative to the reference, by ffmpeg-skill/sync (audio
    # cross-correlation in the Skill; the agent records the fact and maps the target timeline). Measurement only: no switching, no edit.
    r.register(SkillSpec("sync_analysis", "1.0", "Time offset (and clock drift) of a recording relative to the reference recording, by audio cross-correlation",
                         {"reference": "media", "second": "media"}, {"observation": "sync"}, ["ffmpeg", "ffprobe", "ffmpeg-skill"], "LOW", True, "AUTO", ["ffmpeg-skill/sync"]))
    # the beat grid of a music bed (ADR-053): ffmpeg-skill/scenes --beats, measurement only (no output). Feeds the beat snap of a
    # take assembly; the agent places a join only on a beat this measurement reports as supported.
    r.register(SkillSpec("beat_analysis", "1.0", "Beat grid of a music track (tempo, beat times, confidence, supported grid points); measurement only",
                         {"asset": "media"}, {"observation": "beats"}, ["ffmpeg", "ffprobe", "ffmpeg-skill"], "LOW", True, "AUTO", ["ffmpeg-skill/scenes"]))
    # explicit multi-camera switch (ADR-045): the production side of multi-source work. ffmpeg-skill/multicam aligns every
    # input to the reference by audio (the same correlation as sync_analysis) then cuts between them on the reference
    # timeline per the user's own switch list -- no speaker detection, no automatic cut decision.
    r.register(SkillSpec("camera_switch", "1.0", "Align 2+ cameras/recorders by audio and cut between them per an explicit switch list",
                         {"inputs": "media[]", "switch": "str"}, {"artifact": "video"}, ["ffmpeg", "ffmpeg-skill"], "HIGH", True, "CONFIRM", ["ffmpeg-skill/multicam"]))
    # ---- ADR-046 Priority A batch: five previously-undeclared ffmpeg-skill scripts, wired as real (phase 1) Skills.
    # video_grid is the third, mutually exclusive way to build PROGRAMME from 2+ video inputs (alongside video_concat /
    # camera_switch); the other four are single-source filter-style ops that compose freely on top of whichever one ran.
    r.register(SkillSpec("video_grid", "1.0", "Composite 2+ clips into one COLSxROWS comparison grid (explicit layout, no auto-detection)",
                         {"inputs": "media[]", "cols": "int", "rows": "int"}, {"artifact": "video"}, ["ffmpeg", "ffmpeg-skill"], "MEDIUM", True, "CONFIRM", ["ffmpeg-skill/grid"]))
    r.register(SkillSpec("video_redact", "1.0", "Blur / pixelate a caller-supplied pixel rectangle for the whole clip (privacy redaction); no face/plate detection",
                         {"asset": "video", "x": "float", "y": "float", "width": "int", "height": "int"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill"], "HIGH", True, "CONFIRM", ["ffmpeg-skill/redact"]))
    r.register(SkillSpec("video_deinterlace", "1.0", "Deinterlace (yadif); quality-only but re-encodes the whole file (lossy), so it is CONFIRM not AUTO",
                         {"asset": "video"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffmpeg-skill"], "LOW", True, "CONFIRM", ["ffmpeg-skill/deinterlace"]))
    # ADR-079: video-editing-skill 0.4.1's CROP (it owns the pixel-rectangle crop now; it calls ffmpeg-skill crop.py itself), not crop.py directly
    r.register(SkillSpec("video_crop", "1.0", "Crop to a caller-supplied exact pixel rectangle; no auto letterbox/aspect detection (that is video_fit/video_fill)",
                         {"asset": "video", "x": "int", "y": "int", "width": "int", "height": "int"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill", "video-editing"], "MEDIUM", True, "CONFIRM", ["video-editing/crop"]))
    r.register(SkillSpec("video_stabilize", "1.0", "Stabilize shaky footage (vidstab, two-pass analysis + render)",
                         {"asset": "video"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffmpeg-skill"], "MEDIUM", True, "CONFIRM", ["ffmpeg-skill/stabilize"]))
    # cropdetect is deliberately NOT a pipeline edit op (ADR-046): it is a read-only measurement (reports a crop
    # rectangle, writes no file) meant to feed video_crop's x/y/width/height, the same "measure, then a separate
    # explicit op acts on it" shape as sync_analysis feeding camera_switch above. It is not in agent/editing.py's
    # OPERATIONS / EDIT_ORDER; it is the analysis kind `crop_rectangle` (ADR-060), whose stable rectangle becomes a
    # CONFIRM decision proposing video_crop (agent/crop.py).
    # slide changes of a talk recording (ADR-091, replacing ADR-057's phase-2 declaration of the same name): slide-sync-skill's measured slide timeline
    # and, with the speaker's deck, the page on screen in each slide; a measurement (analysis kind slide_timeline) that needs the package and its
    # engine readiness (`slide-sync:DETECT`, from its doctor). Never a slide's meaning; nothing is decided from it here.
    r.register(SkillSpec("slide_sync", "1.0", "Slide changes of a talk recording (picture cuts held a minimum time) and, with the deck, the page on screen in each slide; measurement only",
                         {"asset": "video", "deck": "pdf|pptx|key|odp"}, {"observation": "slide_timeline", "events": "SLIDE"}, ["slide-sync", "slide-sync:DETECT"], "LOW", True, "AUTO",
                         ["slide-sync/detect"]))
    # document verification (ADR-095, replacing ADR-057's phase-2 `document_verification`): artifacts-skill's structural checks of a document that goes
    # out with the video, with a policy forbidding leftover placeholder text; read-only, so AUTO. QA gates on its checks (a FAIL check: REVIEW)
    r.register(SkillSpec("document_verify", "1.0", "Structural verification of a document that goes out with the video (script, report, slides): leftover placeholder text, "
                                                     "page / slide facts, encryption, scripts; read-only, writes nothing",
                         {"document": "file"}, {"qa": "document"}, ["artifacts-skill", "artifacts-skill:VERIFY"], "LOW", True, "AUTO", ["artifacts-skill/verify"]))
    # ADR-114 (roadmap step 29): the motion.layer clip rendered by hyperframes-skill (template + values or a scene request → scene → render, ProRes 4444
    # with alpha, IN / LOOP / OUT on request) for motion-graphics-skill's rendered_layer to place
    r.register(SkillSpec("html_scene_layer", "1.0", "Render an animated overlay (a hyperframes-skill template or scene request) to ProRes 4444 with alpha, with "
                         "IN / LOOP / OUT segments on request, for motion.layer (motion-graphics-skill rendered_layer) to place",
                         {"template": "str", "values": "json", "request": "json"}, {"artifact": "INTERMEDIATE"}, ["hyperframes-skill", "hyperframes-skill:RENDER"], "MEDIUM",
                         False, "CONFIRM", ["hyperframes-skill/render"]))
    # a clip made from nothing (ADR-151, roadmap step 18; replacing ADR-080's handoff of the same name): hyperframes-skill's style template filled with the copy,
    # stretched to the length, then scene and render (h264, or ProRes 4444 with alpha), for a plan with no source media. The same tool as html_scene_layer
    r.register(SkillSpec("html_scene_render", "1.0", "Make a clip from nothing with hyperframes-skill: a style preset (neon, minimal, swiss, glitch, corporate, wafu) filled with the copy, "
                         "locked to a tempo, at the length and shape asked for, rendered and verified (h264, or ProRes 4444 with alpha, optionally a loop); no source media",
                         {"style": "str", "copy": "text", "duration": "seconds"}, {"artifact": "video"}, ["hyperframes-skill", "hyperframes-skill:RENDER"], "MEDIUM",
                         False, "CONFIRM", ["hyperframes-skill/render"]))
    # measured motion graphics (ADR-093, replacing ADR-057's phase-2 `measured_motion_graphics`): remotion-ffmpeg-skill's pipeline (analyze → render, verified)
    # draws one composition that keeps the source's clock over the edited picture, on the user's own Remotion project; never delivers (the agent does)
    r.register(SkillSpec("measured_motion", "1.0", "One Remotion composition (captions, pulses on peaks / beats, titles, picture-in-picture) over the picture, timed from ffmpeg-skill "
                                                     "measurements and verified against its timeline; the user's Remotion project",
                         {"asset": "video", "project": "dir", "comp": "str"}, {"artifact": "INTERMEDIATE"}, ["remotion-ffmpeg-skill", "remotion-ffmpeg-skill:PIPELINE"], "MEDIUM",
                         False, "CONFIRM", ["remotion-ffmpeg-skill/pipeline"]))
    # a music bed for the mix (ADR-092, replacing ADR-057's phase-2 `sound_design`): sound-design-skill picks and fits one of the user's licensed library
    # files (no engine) or generates one (ACE-Step 1.5), at the mix's length; audio-production MIX places it as its last input
    r.register(SkillSpec("bgm_library", "1.0", "A music bed from the user's own library (declared licence, tags / mood), trimmed or looped to the mix's length; no engine",
                         {"library": "dir", "duration": "seconds"}, {"artifact": "audio"}, ["sound-design", "sound-design:LIBRARY"], "MEDIUM", True, "CONFIRM",
                         ["sound-design/library-pick"]))
    # ADR-177: the picture's own sound as a WAV, the programme MIX_AT places the effects on (a video input's audio is checked against the container's length by audio-production)
    r.register(SkillSpec("audio_extract", "1.0", "The picture's own sound as a WAV (the picture is dropped; ffmpeg-skill/audio with an audio output extension)",
                         {"asset": "video"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffprobe", "ffmpeg-skill"], "LOW", True, "AUTO", ["ffmpeg-skill/audio"]))
    # ADR-177: the cue sheet of the YouTube pass's sound effects: sound-design-skill sfx-cues at the plan's cut and emphasis times, from the user's licensed library
    r.register(SkillSpec("sfx_cues", "1.0", "A cue sheet of sound effects (effect, library file, start, gain) at the cut and emphasis times the plan gives, from the user's own library (declared licence)",
                         {"library": "dir", "cuts": "seconds[]", "emphasis": "seconds[]"}, {"artifact": "sfx-cues@1"}, ["sound-design", "sound-design:LIBRARY"], "MEDIUM", True, "CONFIRM",
                         ["sound-design/sfx-cues"]))
    r.register(SkillSpec("bgm_generate", "1.0", "A generated music bed (ACE-Step 1.5) from a prompt at the mix's length; EXPERIMENTAL, not checked against existing recordings",
                         {"prompt": "text", "duration": "seconds"}, {"artifact": "audio"}, ["sound-design", "sound-design:BGM_GENERATE"], "MEDIUM", False, "CONFIRM",
                         ["sound-design/generate-bgm"]))
    # ---- text on screen and the shot table (ADR-090 addendum 1, roadmap step 33): detection-skill measurements asked for explicitly (text.detect /
    # shots.detect), each with its own readiness from the doctor (`detection:TEXT`: Tesseract and tessdata; `detection:SHOTS`: PySceneDetect). The
    # text replaces ADR-057's `visual_detection` handoff; ffmpeg-skill `scenes` stays the fast cut list (scene_detection) and the default providers do not change
    r.register(SkillSpec("text_detection", "1.0", "Text on screen: OCR lines with their boxes on sampled frames (Tesseract, ja / en); measurement only",
                         {"asset": "video"}, {"observation": "screen_text"}, ["detection", "detection:TEXT"], "LOW", True, "AUTO", _pinned("text_detection")))
    r.register(SkillSpec("shot_detection", "1.0", "Frame-accurate shot table: every shot's start / end in frames and seconds and its boundary (cut / gradual); measurement only",
                         {"asset": "video"}, {"observation": "shot_table"}, ["detection", "detection:SHOTS"], "LOW", True, "AUTO", _pinned("shot_detection")))
    # ---- blur faces (ADR-090): detection-skill's face boxes linked into redact rectangles (analysis kind face_tracks, a measurement that
    # needs the package and its own FACES readiness `detection:FACES` from its doctor: opencv, the YuNet file and ffmpeg-skill frames), then
    # an approved video.redact_faces executed by ffmpeg-skill: each segment cut out frame-accurately, its rectangles redacted, every piece
    # put back over the source at its own time by broll (A's timeline and audio unchanged). Never an identity; no text / object redaction.
    r.register(SkillSpec("face_detection", "1.0", "Face boxes on frames sampled every N seconds, linked over time into redact rectangles (detection-skill faces + tracks); "
                                                    "measurement only, never an identity",
                         {"asset": "video"}, {"observation": "face_tracks"}, ["detection", "detection:FACES"], "LOW", False, "AUTO", _pinned("face_detection")))
    r.register(SkillSpec("face_redact_segment", "1.0", "Cut a time segment that holds measured faces out of the source, frame-accurately, to be blurred",
                         {"asset": "video", "segments": "str"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffmpeg-skill"], "HIGH", True, "CONFIRM", ["ffmpeg-skill/cut"]))
    r.register(SkillSpec("face_redact_blur", "1.0", "Blur / pixelate one measured face rectangle on a cut segment (the segment is the rectangle's own span)",
                         {"asset": "video", "x": "int", "y": "int", "width": "int", "height": "int"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill"], "HIGH", True, "CONFIRM", ["ffmpeg-skill/redact"]))
    r.register(SkillSpec("face_redact_composite", "1.0", "Put every blurred segment back over the source at its own time (broll cutaways; the source's timeline and audio unchanged)",
                         {"asset": "video", "inserts": "artifact[]"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffmpeg-skill"], "HIGH", True, "CONFIRM", ["ffmpeg-skill/broll"]))
    r.register(SkillSpec("cropdetect_analysis", "1.0", "Measure black letterbox/pillarbox bars and report the crop rectangle that removes them (measurement only, no output file)",
                         {"asset": "video"}, {"observation": "crop_rectangle"}, ["ffmpeg", "ffmpeg-skill"], "LOW", True, "AUTO", ["ffmpeg-skill/cropdetect"]))
    # ---- Phase 3 finishing Skills (ADR-031 / ADR-032): subtitle-skill replaces the former `caption_generation` declaration (which cited
    # ffmpeg-skill/caption directly); each Skill is reached only through its own package tool and needs the package capability
    r.register(SkillSpec("subtitle_generation", "1.0", "Transcript cues → SRT / WebVTT sidecar (mapped onto the delivered timeline)", {"transcript": "observation"}, {"artifact": "CAPTIONS"},
                         ["subtitle"], "LOW", True, "CONFIRM", ["subtitle/generate"]))
    r.register(SkillSpec("subtitle_burn_in", "1.0", "Burn the subtitle document into the picture (subtitle-skill render → ffmpeg-skill/caption)", {"asset": "video", "captions": "artifact"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffprobe", "ffmpeg-skill", "subtitle", "encoder:libx264", "filter:subtitles"], "MEDIUM", True, "CONFIRM", ["subtitle/render"]))
    # ADR-063: the same render with mode "mux" (subtitle-skill owns it; ffmpeg-skill/caption --mode mux underneath): no re-encode, no subtitles filter
    r.register(SkillSpec("subtitle_mux", "1.0", "Mux the subtitle document into the video as a soft, player-toggleable track (subtitle-skill render mode mux → ffmpeg-skill/caption)",
                         {"asset": "video", "captions": "artifact"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffprobe", "ffmpeg-skill", "subtitle"], "LOW", True, "CONFIRM", ["subtitle/render"]))
    # ADR-052 (amends ADR-002): the IR's cut list as an editor timeline. ffmpeg-skill/render --export-timeline reads only the
    # sources (probing their durations / rates) and writes a text document; nothing is encoded, so no encoder capability.
    r.register(SkillSpec("timeline_export", "1.0", "The cut list (kept source ranges in programme order) as an editor timeline: OpenTimelineIO, FCPXML or CMX 3600 EDL",
                         {"asset": "video", "format": "otio|fcpxml|edl"}, {"artifact": "TIMELINE"}, ["ffprobe", "ffmpeg-skill"], "LOW", True, "AUTO", ["ffmpeg-skill/render"]))
    r.register(SkillSpec("thumbnail_frame", "1.0", "One video frame at an explicit timestamp as a PNG / JPEG", {"asset": "video", "at": "float"}, {"artifact": "THUMBNAIL"},
                         ["ffmpeg", "ffprobe", "ffmpeg-skill", "thumbnail"], "LOW", True, "CONFIRM", ["thumbnail/extract_frame"]))
    r.register(SkillSpec("thumbnail_render", "1.0", "A video frame with a caption rendered as a thumbnail document", {"asset": "video", "at": "float", "text": "str"}, {"artifact": "THUMBNAIL"},
                         ["ffmpeg", "ffprobe", "ffmpeg-skill", "thumbnail"], "LOW", True, "CONFIRM", ["thumbnail/render"]))
    # ADR-104: thumbnail-skill 0.1.12 .. 0.1.15 -- the same document rendered as A/B variants, with its layers, or once per table row and platform
    # preset; and the frame chosen from detection-skill's faces (with attributes) ranked by thumbnail-skill choose_frame (two measurements)
    r.register(SkillSpec("thumbnail_variants", "1.0", "N documented A/B variants of the captioned thumbnail (layout, palette, frame), each checked at phone size; variant 1 is the document as given",
                         {"asset": "video", "at": "float", "text": "str"}, {"artifact": "THUMBNAIL"}, ["ffmpeg", "ffprobe", "ffmpeg-skill", "thumbnail"], "LOW", True, "CONFIRM",
                         ["thumbnail/render_variants"]))
    r.register(SkillSpec("thumbnail_layers", "1.0", "The thumbnail and every composited layer as a PNG with a manifest that rebuilds it pixel for pixel",
                         {"asset": "video", "at": "float"}, {"artifact": "THUMBNAIL"}, ["ffmpeg", "ffprobe", "ffmpeg-skill", "thumbnail"], "LOW", True, "CONFIRM",
                         ["thumbnail/render_layers"]))
    r.register(SkillSpec("thumbnail_batch", "1.0", "One thumbnail per row of the user's table and per platform preset, each laid out on the preset's canvas",
                         {"asset": "video", "at": "float", "table": "csv"}, {"artifact": "THUMBNAIL"}, ["ffmpeg", "ffprobe", "ffmpeg-skill", "thumbnail"], "LOW", True, "CONFIRM",
                         ["thumbnail/render_batch"]))
    r.register(SkillSpec("face_attributes", "1.0", "Face boxes with measured attributes (size, pose, sharpness, eyes open) on frames sampled every N seconds "
                                                   "(detection-skill faces --attributes); measurement only, never an identity",
                         {"asset": "video"}, {"observation": "face_attributes"}, ["detection", "detection:FACES"], "LOW", False, "AUTO", _pinned("face_attributes")))
    r.register(SkillSpec("thumbnail_frame_ranking", "1.0", "Rank the sampled frames of a face_attributes file by a stated weighted formula (thumbnail-skill choose_frame); "
                                                           "reads no pixels, the ranking suggests",
                         {"observation": "face_attributes"}, {"observation": "frame_ranking"}, ["thumbnail"], "LOW", True, "AUTO", ["thumbnail/choose_frame"]))
    for name, typ, desc, inputs, risk in (
        ("color_strip_dovi", "STRIP_DOVI", "Strip Dolby Vision side data", {"asset": "video"}, "LOW"),
        ("color_hdr_to_sdr", "HDR_TO_SDR", "Tone-map an HDR source to SDR BT.709", {"asset": "video"}, "MEDIUM"),
        ("color_primary_correction", "PRIMARY_CORRECTION", "Typed primary colour correction: exposure, contrast, saturation, white balance (temperature + tint), gamma, lift / gain, levels, a curves preset", {"asset": "video"}, "MEDIUM"),
        ("color_lut", "LUT_APPLY", "Apply a 3D .cube LUT", {"asset": "video", "lut": "cube"}, "MEDIUM"),
        ("color_retag", "RETAG", "Re-tag the colour metadata (bt709 / bt2020-pq / bt2020-hlg / bt601)", {"asset": "video", "target": "str"}, "LOW"),
        # ADR-100: color-grading-skill 0.5.0; each gated by the Skill's doctor per operation (`color-grading:<TYPE>`: OCIO_TRANSFORM needs the
        # optional PyOpenColorIO, MATCH_CAMERA / LEGALIZE need ffmpeg-skill 3.1.6+)
        ("color_ocio", "OCIO_TRANSFORM", "Convert colour spaces as an OpenColorIO config names them (source space -> destination space or display / view, optional look)",
         {"asset": "video", "source_space": "str"}, "MEDIUM"),
        ("color_match_camera", "MATCH_CAMERA", "Match this camera's colour to a reference camera's video (a fitted correction applied as a 3D LUT)", {"asset": "video", "reference": "video"}, "MEDIUM"),
        ("color_legalize", "LEGALIZE", "Soft-clip into broadcast-legal levels (BT.709 legal range or the EBU R 103 tolerance)", {"asset": "video"}, "LOW"),
    ):
        r.register(SkillSpec(name, "1.0", desc, inputs, {"artifact": "INTERMEDIATE"}, ["ffmpeg", "ffprobe", "ffmpeg-skill", "color-grading", f"color-grading:{typ}"], risk, True, "CONFIRM", ["color-grading/run"]))
    r.register(SkillSpec("motion_graphics", "1.0", "Render the motion-graphics elements (titles, lower thirds, text / image / video overlays, bugs, chapters, progress, countdowns, stickers, hooks, memes, shapes) onto the picture (one request per subject)", {"asset": "video", "elements": "list"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffprobe", "ffmpeg-skill", "motion-graphics"], "MEDIUM", True, "CONFIRM", ["motion-graphics/run"]))
    # ADR-066 (roadmap step 9, replacing ADR-057's phase-2 `media_ingest`): a card folder copied by ingest-skill to the destinations the user
    # named, each copy read back; CONFIRM always (it writes the user's drives), never AUTO. The inventory of the copy becomes the new assets.
    r.register(SkillSpec("media_offload", "1.0", "Verified offload of a camera card / recorder folder to the destinations the user names: checksum read-back copies, "
                         "dual backup, ingest-manifest.json and ASC MHL per destination, clip inventory of the copy", {"source": "card|folder", "destinations": "list"},
                         {"assets": "media", "observation": "ingest_clip"}, ["ingest"], "MEDIUM", True, "CONFIRM", ["ingest/offload"]))
    # ADR-073 (roadmap step 9, voice-enhance-skill's roadmap step 8; replacing ADR-057's phase-2 `voice_enhancement`): one skill per operation,
    # each needing ffmpeg-skill (the Skill's media engine), the package and the Skill's own per-operation readiness (`voice-enhance:<TYPE>`,
    # from its doctor: the engine installed). CONFIRM always (ADR-073 addendum 1): BLEED_REDUCE is STABLE from voice-enhance-skill 1.0.0, ISOLATE / DEREVERB EXPERIMENTAL.
    for name, typ, desc, inputs in (
        ("voice_isolate", "ISOLATE", "AI voice isolation (DeepFilterNet3): noise and background removed, a 48 kHz mono stem; EXPERIMENTAL",
         {"asset": "audio", "atten_lim_db": "float"}),
        ("voice_dereverb", "DEREVERB", "Dereverberation (WPE, nara_wpe): late room reverberation removed at the stream's own rate and channels; EXPERIMENTAL",
         {"asset": "audio", "taps": "int", "delay": "int", "iterations": "int"}),
        ("voice_bleed_reduce", "BLEED_REDUCE", "Mic-bleed reduction between time-aligned microphone tracks (crosstalk, no weights): one mono track per mic; STABLE",
         {"assets": "audio[]", "dominance_db": "float"}),
    ):
        r.register(SkillSpec(name, "1.0", desc, inputs, {"artifact": "INTERMEDIATE"}, ["ffmpeg-skill", "voice-enhance", f"voice-enhance:{typ}"], "MEDIUM", True, "CONFIRM", _pinned(name)))
    # ADR-077 (imagemagick-skill's roadmap step 4, agent side): an `edit.overlay` image prepared before video-editing composites it -- GPS / EXIF
    # stripped (orientation baked in), resized to the user's box (fit | fill | exact), padded to that canvas -- each a new file, the user's never
    # written. Each needs the package and the Skill's own per-tool readiness (`imagemagick-skill:<TYPE>`, from its doctor's tools.<name>.usable);
    # they run as part of the overlay decision (its approval, CONFIRM by default).
    for name, typ, tool, desc, inputs in (
        ("image_strip", "STRIP", "imagemagick-skill/strip", "Remove GPS / EXIF from an overlay image, baking its EXIF orientation into the pixels (ImageMagick only)",
         {"image": "png|jpg"}),
        ("image_prepare", "RESIZE", "imagemagick-skill/resize", "Resize an overlay image to the user's box: fit (inside, no distortion), fill (cover and centre-crop) or exact",
         {"image": "png|jpg", "width": "int", "height": "int", "mode": "fit|fill|exact"}),
        ("image_pad", "PAD", "imagemagick-skill/pad", "Pad a fitted overlay image to the user's exact canvas with a given colour (or transparency)",
         {"image": "png|jpg", "width": "int", "height": "int", "color": "str", "gravity": "str"}),
    ):
        r.register(SkillSpec(name, "1.0", desc, inputs, {"artifact": "image"}, ["imagemagick-skill", f"imagemagick-skill:{typ}"], "LOW", True, "CONFIRM", [tool]))
    # ADR-085 (roadmap step 9 dubbing; dubbing-skill's roadmap step 9, agent side, as its ADR-012 hands it over): the programme's dialogue replaced by the
    # user's translated cues, spoken by a local engine over the programme's own sound. Needs ffmpeg-skill (the Skill's media engine), the package and its
    # own readiness of DUB (`dubbing:DUB`, from its doctor: the engine installed). CONFIRM always: a synthetic voice replaces someone's words (DUB is STABLE from dubbing-skill 1.0.0, ADR-085 addendum 1).
    r.register(SkillSpec("speech_dub", "1.0", "Dub the programme's dialogue: the user's translated cues spoken by a local TTS engine, fitted to each source segment, over the "
                         "programme's own sound (ducked), picture stream-copied; a reference voice only with its owner's consent record; STABLE",
                         {"asset": "video", "cues": "srt|vtt|json", "lang": "bcp47"}, {"artifact": "INTERMEDIATE"}, ["ffmpeg-skill", "dubbing", "dubbing:DUB"], "HIGH", False, "CONFIRM",
                         ["dubbing/dub"]))
    # ADR-087 (publish-skill's roadmap step 6, agent side; replacing ADR-057's phase-2 `platform_publish`): a QC-passed deliverable uploaded with its
    # metadata to a platform publish-skill implements. Never a pipeline operation: render runs its offline plan and dry run; the upload is
    # `video-agent publish <artifact> --confirm <token>` by a human. CONFIRM always (outward-facing, cannot be undone).
    r.register(SkillSpec("publish_upload", "1.0", "Upload a QC-passed, delivered deliverable with its metadata to a delivery platform (publish-skill): offline plan and dry run "
                         "at render, the upload only with the dry run's confirmation token typed by a human; EXPERIMENTAL",
                         {"artifact": "delivery", "platform": "str"}, {"receipt": "upload"}, ["publish"], "HIGH", False, "CONFIRM", ["publish/upload"]))
    # ADR-089 (nle-bridge-skill's roadmap step 7, agent side): the project IR the agent executes handed to nle-bridge, which writes the subject's
    # timeline as OTIO / FCP7 XML / EDL (+ SRT), or a conform package (+ relink manifest, zip). Files only, no media, AUTO by default like timeline_export.
    r.register(SkillSpec("nle_export", "1.0", "The subject's timeline for Premiere Pro / DaVinci Resolve from the project IR: OTIO, FCP7 XML, CMX 3600 EDL and an SRT "
                         "sidecar (nle-bridge-skill), every loss a named warning", {"project": "project_ir", "subject": "str"}, {"artifact": "TIMELINE"},
                         ["nle-bridge"], "LOW", True, "AUTO", ["nle-bridge/export"]))
    r.register(SkillSpec("nle_conform", "1.0", "A conform package for an NLE from the project IR: the timelines, the plan, a relink manifest (sha256, start timecode, "
                         "ranges used) and a zip (nle-bridge-skill)", {"project": "project_ir", "subject": "str"}, {"artifact": "TIMELINE"},
                         ["nle-bridge"], "LOW", True, "AUTO", ["nle-bridge/conform"]))
    r.register(SkillSpec("qc_check", "1.0", "Quality control report of a deliverable (qc-skill; the final promotion gate)", {"artifact": "delivery|captions"}, {"qa": "qc"},
                         ["ffprobe", "qc"], "LOW", True, "AUTO", ["qc/check"]))
    # ---- ADR-057 (roadmap step 1): every other job of the ecosystem, declared for phase 2 so a plan that asks for it (`job.<skill>`)
    # shows an ADR-051 handoff naming the owning package and its install command (skills/ecosystem.py). No adapter here: never selected.
    # Tool ids are named after the job until an adapter catalogs the package's real tools (roadmap step 9).
    for spec in ECOSYSTEM_JOB_SKILLS:
        r.register(spec)
    r.register(SkillSpec("semantic_deletion", "0.1", "Remove content based on meaning", {"asset": "video", "ranges": "ranges"}, {"artifact": "INTERMEDIATE"},
                         ["ffmpeg", "ffmpeg-skill"], "HIGH", False, "CONFIRM", ["ffmpeg-skill/cut"], phase=4))
    return r
