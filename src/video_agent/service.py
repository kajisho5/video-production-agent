"""Orchestration service: the lifecycle glue used by the CLI (and later by a queue or UI).
Request → Requirements → Intent → Analysis → Inference → Decision → Plan → IR → Validate → Execute → QA → Report."""
from __future__ import annotations

import hmac
from time import monotonic as _monotonic
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import __version__
from .agent import build_plan, decide, extract_requirements, infer, resolve_intent
from .agent.ai_reasoning import AIReasoner, build_request, to_inferences
from .agent import brief as brief_task
from .agent import templates as templates_task
from .agent import relative as relative_task
from .project.hashing import plan_hash as plan_hash_of
from .agent import motion_brief as motion_brief_task
from .agent import blank as blank_task
from .agent.editing import EditRequirementError
from .agent.decision_engine import basis_rows
from .agent.production_plan import plan_status
from .agent.editing import PROGRAMME, delivery_subjects, parse_edit_requirements
from .agent.editing import REQUIREMENT_KEYS as _EDIT_REQUIREMENT_KEYS
from .agent.ingest import IngestRecord
from .agent.handoffs import check_job_keys
from .agent.speakers import check_speaker_keys, speaker_assign_requested, speaker_kind
from .agent import measurements as measurements_task
from .agent import deadline as deadline_task
from .agent import chunks as chunks_task
from .agent import follow as follow_task
from .skills.handoff_contracts import handoff_request
from .agent.voice import check_voice_keys
from .agent.faces import REQUIREMENT_KEYS as _FACE_REQUIREMENT_KEYS, check_face_keys, face_kind
from .agent.dubbing import check_dub_keys, user_files as dub_user_files
from .agent.publish import check_publish_keys
from .agent.slides import check_slide_keys, slide_kind
from .agent.bgm import check_bgm_keys
from .agent import microphones as mic_task
from .agent import qc_checks as qc_checks_task
from .agent import transcript_verify as verify_task
from .agent import transcribe_options as transcribe_task
from . import preferences as prefs_task
from . import entities as entities_task
from .agent.remotion import check_remotion_keys
from .agent.html_layer import PREFIX as HTML_LAYER_PREFIX, SUBJECT as HTML_LAYER_SUBJECT, check_html_layer_keys, layer_id as html_layer_id
from .agent.documents import SKILL as DOCUMENT_SKILL, check_document_keys
from .agent.requirements import requirement_map
from .artifacts import ArtifactError, ArtifactStore, artifact_id, delivery_name
from .audit import build_provenance, build_receipt, write_audit
from .capabilities import CapabilityResolver
from .context import ProductionContext, build_contexts, contexts_at, contexts_between, infer_from_contexts
from .execution import CompileError, Executor, compile_ir
from .execution.compiler import tool_version_of
from .jobs import Job, JobStore
from .media import MediaAnalyzer
from .temporal import session_for_asset
from .media.analysis import ANALYSIS_KINDS, CORE_KINDS, SYNC_MIN_CONFIDENCE_DEFAULT, AnalysisBudget, AnalysisRequest, normalize_strategy, targeted_kinds
from .models import Artifact, Inference, Observation, Request, new_id, now_iso
from .policy.rules import SYSTEM_CONSTRAINTS, Rule, resolve_rules
from .profiles import load_profile
from .providers import AIProvider, AIProviderError, get_provider
from .project import ProjectIR, load_ir, save_ir, validate_ir
from .project.diff import plan_diff
from .project.ir import snapshot_path
from .media.analyzer import AnalysisResult
from .qa import run_qa
from .skills import ProvidesFinding, check_all, default_registry
from .skills.ecosystem import component, install_commands, repository
from .skills.providers import default_providers, explicit_providers
from .tools import ToolRouter
from .tools.discovery import job_temp_dir
from .tools.ffmpeg_skill import FfmpegSkillAdapter
from .tools.ffmpeg_skill import PACKAGE as FFMPEG_SKILL_PACKAGE
from .tools.ffmpeg_skill.adapter import PathPolicy
from .tools.ffmpeg_skill.locate import locate_ffmpeg_skill
from .tools.media_analysis import PACKAGE as MEDIA_ANALYSIS_PACKAGE, MediaAnalysisAdapter, locate_media_analysis
from .tools.transcription import PACKAGE as TRANSCRIPTION_PACKAGE, TRANSCRIBE_TOOL, TranscriptionAdapter, locate_transcription
from .tools.video_editing import PACKAGE as VIDEO_EDITING_PACKAGE, VideoEditingAdapter, lift_observation, locate_video_editing
from .tools.audio_production import PACKAGE as AUDIO_PRODUCTION_PACKAGE, AudioProductionAdapter, locate_audio_production
from .tools.audio_production import lift_measurement as lift_audio_measurement, lift_observation as lift_audio_observation
from .tools.color_grading import PACKAGE as COLOR_GRADING_PACKAGE, ColorGradingAdapter, lift_observation as lift_color_observation, locate_color_grading
from .tools.motion_graphics import PACKAGE as MOTION_GRAPHICS_PACKAGE, MotionGraphicsAdapter, lift_observation as lift_graphics_observation, locate_motion_graphics
from .tools.qc import PACKAGE as QC_PACKAGE, QcAdapter, lift_report as lift_qc_report, locate_qc
from .tools.subtitle import PACKAGE as SUBTITLE_PACKAGE, SubtitleAdapter, lift_result as lift_subtitle_result, locate_subtitle
from .tools.thumbnail import PACKAGE as THUMBNAIL_PACKAGE, ThumbnailAdapter, lift_observation as lift_thumbnail_observation, locate_thumbnail
from .tools.ingest import PACKAGE as INGEST_PACKAGE, IngestAdapter, locate_ingest
from .tools.detection import PACKAGE as DETECTION_PACKAGE, DetectionAdapter, locate_detection
from .tools.diarization import PACKAGE as DIARIZATION_PACKAGE, DiarizationAdapter, locate_diarization
from .tools.slide_sync import PACKAGE as SLIDE_SYNC_PACKAGE, SlideSyncAdapter, locate_slide_sync
from .tools.remotion import PACKAGE as REMOTION_PACKAGE, RemotionAdapter, locate_remotion
from .tools.hyperframes import PACKAGE as HYPERFRAMES_PACKAGE, HyperframesAdapter, locate_hyperframes
from .tools.artifacts import PACKAGE as ARTIFACTS_PACKAGE, ArtifactsAdapter, locate_artifacts
from .tools.sound_design import PACKAGE as SOUND_DESIGN_PACKAGE, SoundDesignAdapter, lift_observation as lift_bgm_observation, locate_sound_design
from .tools.imagemagick import PACKAGE as IMAGEMAGICK_PACKAGE, ImageMagickAdapter, lift_observation as lift_image_observation, locate_imagemagick
from .tools.voice_enhance import PACKAGE as VOICE_ENHANCE_PACKAGE, VoiceEnhanceAdapter, lift_observation as lift_voice_observation, locate_voice_enhance
from .tools.dubbing import PACKAGE as DUBBING_PACKAGE, DubbingAdapter, lift_observation as lift_dub_observation, locate_dubbing
from .tools.publish import PACKAGE as PUBLISH_PACKAGE, PLAN_OK as PUBLISH_PLAN_OK, TOOL_UPLOAD as PUBLISH_TOOL, PublishAdapter, locate_publish
from .tools.nle_bridge import PACKAGE as NLE_BRIDGE_PACKAGE, NleBridgeAdapter, lift_observation as lift_nle_observation, locate_nle_bridge
from .agent.nle import check_nle_keys
from .tools.ingest import TOOL_INVENTORY as INGEST_INVENTORY, TOOL_OFFLOAD as INGEST_OFFLOAD, TOOL_VERIFY as INGEST_VERIFY
from .agent import offload as offload_task
from .agent.finishing import COLOR_KEYS, ELEMENT_TYPES, MOTION_KEYS, MOTION_OPTION_KEYS, parse_color_requirements, parse_motion_requirements, parse_thumbnail_requirements, qc_requested
from .agent.finishing import QC_REFERENCE_KEYS, parse_qc_reference
from .agent.finishing import THUMBNAIL_KEYS as _THUMBNAIL_REQUIREMENT_KEYS, THUMBNAIL_SKILLS
from .agent.thumbnail_features import PATH_KEYS as _THUMBNAIL_PATH_KEYS, thumbnail_faces_kinds   # ADR-104
from .agent.timeline import TIMELINE_KEY, parse_timeline_requirement
from .agent.takes import AI_INTENT as TAKE_AI_INTENT, BEAT_KIND, REQUIREMENT_KEYS as _TAKES_REQUIREMENT_KEYS, parse_takes_requirements
from .agent import delivery_presets as dpresets_task
from .agent import transcript_edit as transcript_edit_task
from .agent import youtube_pass as ytp_task
from .agent import punch_in_pass as pip_task
from .agent import chapters as chapters_task
from .agent import shorts as shorts_task
from .agent import semantic_delete as semantic_task
from .agent import edit_view as edit_view_task
from .agent import word_cut as word_cut_task
from .agent.subtitles import REQUIREMENT_KEYS as _SUBTITLE_REQUIREMENT_KEYS
from .agent.subtitles import parse_subtitle_requirements
from .agent.qc import WARN_PROMOTION_DEFAULT, WARN_PROMOTION_KEY, qc_verdict_of, stage_for
from .agent.audio import REQUIREMENT_KEYS as _AUDIO_REQUIREMENT_KEYS
from .agent.audio import parse_audio_requirements
from .agent.decision import APPROVAL_KEYS as _DECISION_APPROVAL_KEYS
from .agent.decision_finishing import APPROVAL_KEYS as _FINISHING_APPROVAL_KEYS
from .tools.base import ToolError


class Service:
    def __init__(self, workspace: Optional[str] = None, ffmpeg_skill_dir: Optional[str] = None, adapter=None, caps: Optional[CapabilityResolver] = None,
                 provider: Optional[AIProvider] = None, media_analysis_dir: Optional[str] = None, transcription_dir: Optional[str] = None, offline: bool = False,
                 video_editing_dir: Optional[str] = None, audio_production_dir: Optional[str] = None, subtitle_dir: Optional[str] = None, thumbnail_dir: Optional[str] = None,
                 color_grading_dir: Optional[str] = None, motion_graphics_dir: Optional[str] = None, qc_dir: Optional[str] = None, ingest_dir: Optional[str] = None):
        self.workspace = str(Path(workspace or os.environ.get("VIDEO_AGENT_WORKSPACE") or "./video-agent-work").resolve())
        self.skill_dir = ffmpeg_skill_dir or os.environ.get("VIDEO_AGENT_FFMPEG_SKILL_DIR")
        self.media_analysis_dir = media_analysis_dir or os.environ.get("VIDEO_AGENT_MEDIA_ANALYSIS_DIR")
        self.transcription_dir = transcription_dir or os.environ.get("VIDEO_AGENT_TRANSCRIPTION_DIR")
        self.video_editing_dir = video_editing_dir or os.environ.get("VIDEO_AGENT_VIDEO_EDITING_DIR")
        self.audio_production_dir = audio_production_dir or os.environ.get("VIDEO_AGENT_AUDIO_PRODUCTION_DIR")
        # Phase 3 finishing Skills (ADR-031 / ADR-032): the same rule — a checkout named by an environment variable, never imported
        self.subtitle_dir = subtitle_dir or os.environ.get("VIDEO_AGENT_SUBTITLE_DIR")
        self.thumbnail_dir = thumbnail_dir or os.environ.get("VIDEO_AGENT_THUMBNAIL_DIR")
        self.color_grading_dir = color_grading_dir or os.environ.get("VIDEO_AGENT_COLOR_GRADING_DIR")
        self.motion_graphics_dir = motion_graphics_dir or os.environ.get("VIDEO_AGENT_MOTION_GRAPHICS_DIR")
        self.qc_dir = qc_dir or os.environ.get("VIDEO_AGENT_QC_DIR")
        self.ingest_dir = ingest_dir or os.environ.get("VIDEO_AGENT_INGEST_DIR")   # ADR-066: ingest-skill's card offload (and ADR-059's URL fetch)
        self.voice_enhance_dir = os.environ.get("VIDEO_AGENT_VOICE_ENHANCE_DIR")   # ADR-073: voice-enhance-skill (isolate / dereverb / bleed-reduce)
        self.dubbing_dir = os.environ.get("VIDEO_AGENT_DUBBING_DIR")   # ADR-085: dubbing-skill (DUB)
        self.publish_dir = os.environ.get("VIDEO_AGENT_PUBLISH_DIR")   # ADR-087: publish-skill (plan / dry run at render; the upload by `video-agent publish`)
        self.nle_bridge_dir = os.environ.get("VIDEO_AGENT_NLE_BRIDGE_DIR")   # ADR-089: nle-bridge-skill (export / conform from the project IR)
        self.imagemagick_dir = os.environ.get("VIDEO_AGENT_IMAGEMAGICK_DIR")   # ADR-077: imagemagick-skill (overlay image resize / pad / strip)
        self.detection_dir = os.environ.get("VIDEO_AGENT_DETECTION_DIR")   # ADR-090: detection-skill (face tracks to blur)
        self.diarization_dir = os.environ.get("VIDEO_AGENT_DIARIZATION_DIR")   # ADR-086: diarization-skill (speaker turns)
        self.slide_sync_dir = os.environ.get("VIDEO_AGENT_SLIDE_SYNC_DIR")   # ADR-091: slide-sync-skill (slide timeline, deck pages)
        self.remotion_dir = os.environ.get("VIDEO_AGENT_REMOTION_DIR")   # ADR-093: remotion-ffmpeg-skill (measured motion graphics)
        self.hyperframes_dir = os.environ.get("VIDEO_AGENT_HYPERFRAMES_DIR")   # ADR-114: hyperframes-skill (the motion.layer clip)
        self.artifacts_dir = os.environ.get("VIDEO_AGENT_ARTIFACTS_DIR")   # ADR-095: artifacts-skill (verification of a document that goes out with the video)
        self.sound_design_dir = os.environ.get("VIDEO_AGENT_SOUND_DESIGN_DIR")   # ADR-092: sound-design-skill (the music bed of the mix)
        self.offline = bool(offline)   # hard constraint for recognition Skills: no remote engine, no model download (never loosened by a request)
        self.caps = caps or CapabilityResolver(self.skill_dir, media_analysis_dir=self.media_analysis_dir, transcription_dir=self.transcription_dir, offline=self.offline,
                                               video_editing_dir=self.video_editing_dir, audio_production_dir=self.audio_production_dir, subtitle_dir=self.subtitle_dir,
                                               thumbnail_dir=self.thumbnail_dir, color_grading_dir=self.color_grading_dir, motion_graphics_dir=self.motion_graphics_dir, qc_dir=self.qc_dir)
        self._adapter = adapter
        self.registry = default_registry()
        self.provider = provider or get_provider()   # NullProvider unless configured: the pipeline never depends on AI
        self.on_progress: List[Callable[[Dict[str, Any]], None]] = []   # ADR-140: each render progress snapshot (tests, embedding hosts)
        self._ai_calls: List[Dict[str, Any]] = []     # provenance.ai_calls for the project being planned
        # Reference Skill package: implemented in this codebase (tools/ffmpeg_skill) whether or not a checkout is installed.
        self.registry.register_package(FFMPEG_SKILL_PACKAGE)
        self.registry.register_package(MEDIA_ANALYSIS_PACKAGE)   # external observation Skill: adapter exists here; availability needs an installation
        self.registry.register_package(TRANSCRIPTION_PACKAGE)    # external recognition Skill (transcription-skill): same rule
        self.registry.register_package(VIDEO_EDITING_PACKAGE)    # external editing Skill (video-editing-skill, ADR-028): same rule
        self.registry.register_package(AUDIO_PRODUCTION_PACKAGE)  # external audio production Skill (audio-production-skill, ADR-030): same rule
        for pkg in (SUBTITLE_PACKAGE, THUMBNAIL_PACKAGE, COLOR_GRADING_PACKAGE, MOTION_GRAPHICS_PACKAGE, QC_PACKAGE):   # Phase 3 finishing Skills (ADR-031 / ADR-032): same rule
            self.registry.register_package(pkg)
        self.registry.register_package(INGEST_PACKAGE)   # ingest-skill's card offload (ADR-066): same rule
        self.registry.register_package(VOICE_ENHANCE_PACKAGE)   # voice-enhance-skill (ADR-073): same rule
        self.registry.register_package(DUBBING_PACKAGE)   # dubbing-skill (ADR-085): same rule
        self.registry.register_package(PUBLISH_PACKAGE)   # publish-skill (ADR-087): same rule
        self.registry.register_package(NLE_BRIDGE_PACKAGE)   # nle-bridge-skill (ADR-089): same rule
        self.registry.register_package(IMAGEMAGICK_PACKAGE)   # imagemagick-skill (ADR-077): same rule
        self.registry.register_package(DETECTION_PACKAGE)   # detection-skill (ADR-090): same rule
        self.registry.register_package(DIARIZATION_PACKAGE)   # diarization-skill (ADR-086): same rule
        self.registry.register_package(SLIDE_SYNC_PACKAGE)   # slide-sync-skill (ADR-091): same rule
        self.registry.register_package(REMOTION_PACKAGE)   # remotion-ffmpeg-skill (ADR-093): same rule
        self.registry.register_package(HYPERFRAMES_PACKAGE)   # hyperframes-skill (ADR-114): same rule
        self.registry.register_package(ARTIFACTS_PACKAGE)   # artifacts-skill (ADR-095): same rule
        self.registry.register_package(SOUND_DESIGN_PACKAGE)   # sound-design-skill (ADR-092): same rule
        if self._adapter is not None:
            self.adapter([])   # injected adapters (tests) declare their packages up front

    # ---- adapters / tools
    def pacing(self, source, output, references=(), profile=None, protect=None, apply=False, confirm=None):
        from .agent.pacing import route
        from .tools.ffmpeg_skill.pacing import PacingAdapter
        return route(self.workspace, PacingAdapter(self.skill_dir, self.workspace), source, output,
                     references, profile, protect, apply, confirm)

    def adapter(self, allowed_inputs: Optional[List[str]] = None) -> ToolRouter:
        """The tool router with every adapter available in this environment: ffmpeg-skill (media engine) and, when
        installed, media-analysis-skill (observation Skill). Adapters are registered here and nowhere else."""
        if self._adapter is not None:
            return self._sync_packages(self._adapter if isinstance(self._adapter, ToolRouter) else ToolRouter([self._adapter]))
        skill = locate_ffmpeg_skill(self.skill_dir)
        policy = PathPolicy(allowed_inputs or [], self.workspace) if allowed_inputs is not None else None
        router = ToolRouter()
        if skill:   # the Reference Skill/engine: unlike every other adapter below, a broken installation here is not
            router.register(FfmpegSkillAdapter(skill, policy))   # caught -- it is the one package this codebase implements unconditionally (registered in __init__ regardless of a checkout), so failing to construct it is a real error, not a "not installed" case for doctor to report
        # Every other Skill package (ADR-038, Phase 4 item 2: capability-driven registration replacing per-Skill
        # hardcoded branches): (locate_fn, workspace/allowed_inputs, constructor). Adding a new Skill package here
        # means adding one row, not a new branch -- the two `roots` shapes below are real, deliberate differences
        # between Skills (media-analysis / transcription default to no extra root when `allowed_inputs` is None;
        # every editing/finishing Skill defaults to the workspace itself, since its output always lands there),
        # preserved exactly rather than smoothed into a false uniformity.
        ma_roots = (list(allowed_inputs) + [self.workspace]) if allowed_inputs is not None else []
        roots = (list(allowed_inputs) + [self.workspace]) if allowed_inputs is not None else [self.workspace]
        engine = str(skill.root) if skill else None
        for located, make in (
            (locate_media_analysis(self.media_analysis_dir),
             lambda sk: MediaAnalysisAdapter(sk, workspace=self.workspace, allowed_inputs=ma_roots, cache_dir=str(Path(self.workspace) / "cache" / "media-analysis"))),
            (locate_transcription(self.transcription_dir),
             lambda sk: TranscriptionAdapter(sk, workspace=str(Path(self.workspace) / "cache" / "transcription"), allowed_inputs=ma_roots, offline=self.offline)),
            (locate_video_editing(self.video_editing_dir),
             lambda sk: VideoEditingAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine or self.skill_dir,
                                             path_policy=policy, native_cut_only=bool(self.skill_dir and not skill))),
            (locate_audio_production(self.audio_production_dir),
             lambda sk: AudioProductionAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine, path_policy=policy)),
            (locate_subtitle(self.subtitle_dir), lambda sk: SubtitleAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine, path_policy=policy)),
            # ADR-104: render_variants measures each variant's text contrast through qc-skill: the agent's own qc-skill checkout when there is one
            (locate_thumbnail(self.thumbnail_dir), lambda sk: ThumbnailAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine, path_policy=policy,
                                                                             qc_skill_dir=_checkout_root(locate_qc(self.qc_dir)))),
            (locate_color_grading(self.color_grading_dir), lambda sk: ColorGradingAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine, path_policy=policy)),
            (locate_motion_graphics(self.motion_graphics_dir), lambda sk: MotionGraphicsAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine, path_policy=policy)),
            (locate_qc(self.qc_dir), lambda sk: QcAdapter(sk, workspace=self.workspace, allowed_inputs=roots, path_policy=policy)),
            (locate_ingest(self.ingest_dir), lambda sk: IngestAdapter(sk)),   # ADR-066: writes only where an approved plan names (checked per call)
            # ADR-073: always told which ffmpeg-skill to use (never its own current-directory search); paths checked per call like the other Skills
            (locate_voice_enhance(self.voice_enhance_dir), lambda sk: VoiceEnhanceAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine, path_policy=policy)),
            # ADR-085: told which ffmpeg-skill to use like voice-enhance; the user's cues / reference voice / consent record are checked inside the allowed roots per call
            (locate_dubbing(self.dubbing_dir), lambda sk: DubbingAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine, path_policy=policy)),
            # ADR-087: reads only registered deliverables / thumbnails / sidecars in the workspace; its run() refuses every pipeline operation
            (locate_publish(self.publish_dir), lambda sk: PublishAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine, path_policy=policy)),
            # ADR-089: reads the job's IR snapshot, writes only under the job's artifacts/; its media probe through the agent's own ffmpeg-skill
            (locate_nle_bridge(self.nle_bridge_dir), lambda sk: NleBridgeAdapter(sk, workspace=self.workspace, ffmpeg_skill_dir=engine)),
            # ADR-077: its scripts run as `python <checkout>/scripts/<tool>.py` (the current directory is never on their sys.path); paths checked per call
            (locate_imagemagick(self.imagemagick_dir), lambda sk: ImageMagickAdapter(sk, workspace=self.workspace, allowed_inputs=roots, path_policy=policy)),
            # ADR-090: a measurement (analysis kind face_tracks); its files land in <workspace>/cache/detection, the input inside the analysis roots,
            # frames from the agent's own ffmpeg-skill checkout (never the Skill's own search)
            (locate_detection(self.detection_dir), lambda sk: DetectionAdapter(sk, workspace=self.workspace, allowed_inputs=ma_roots, ffmpeg_skill_dir=engine)),
            # ADR-086: a measurement (analysis kind speaker_turns); the turns file lands in <workspace>/cache/diarization, the input inside the analysis roots
            (locate_diarization(self.diarization_dir), lambda sk: DiarizationAdapter(sk, workspace=self.workspace, allowed_inputs=ma_roots)),
            # ADR-091: a measurement (analysis kind slide_timeline); its files land in <workspace>/cache/slide-sync, the video and the deck inside the analysis roots
            (locate_slide_sync(self.slide_sync_dir), lambda sk: SlideSyncAdapter(sk, workspace=self.workspace, allowed_inputs=ma_roots, ffmpeg_skill_dir=engine)),
            # ADR-093: its scripts run as `python <checkout>/scripts/<tool>.py`; the source, the project and the user's files inside the allowed roots
            (locate_remotion(self.remotion_dir), lambda sk: RemotionAdapter(sk, workspace=self.workspace, allowed_inputs=roots, path_policy=policy)),
            # ADR-114: `node <checkout>/bin/hyperframes-skill.mjs <tool>`; the user's scene request / font inside the allowed roots, everything it writes in
            # the job; its render cross-checked with the agent's own ffmpeg-skill checkout
            (locate_hyperframes(self.hyperframes_dir), lambda sk: HyperframesAdapter(sk, workspace=self.workspace, allowed_inputs=roots, path_policy=policy, ffmpeg_skill_dir=engine)),
            # ADR-095: a read-only plan step (QA gates on its checks); the document is a user file inside the allowed roots
            (locate_artifacts(self.artifacts_dir), lambda sk: ArtifactsAdapter(sk, allowed_inputs=roots)),
            # ADR-092: a plan step writing the bed into the job; the library is a user folder inside the allowed roots
            (locate_sound_design(self.sound_design_dir), lambda sk: SoundDesignAdapter(sk, workspace=self.workspace, allowed_inputs=roots, ffmpeg_skill_dir=engine, path_policy=policy)),
        ):
            if located:
                try:
                    router.register(make(located))
                except ToolError:
                    pass   # incompatible / broken installation: doctor reports it; the tool stays unavailable rather than half-usable
        return self._sync_packages(router)

    def _sync_packages(self, router: ToolRouter) -> ToolRouter:
        """Every registered adapter declares its Skill package; the registry records it (with the detected version)."""
        for pkg in router.packages():
            self.registry.register_package(pkg)
        return router

    def _providers(self, user_requirements: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, str], Dict[str, str]]:
        """(explicit, default) per-skill provider choices for `SkillRegistry.select_tool()`'s collision policy
        (docs/CAPABILITY_MODEL.md): Tier 1 from `--set provider.<skill>=<package>` in this request's own
        requirements (none, for calls with no request in scope, e.g. `doctor` / `skills`), Tier 2 from this
        workspace's provider policy (OS-level default, overridden by `<workspace>/providers.json`)."""
        return explicit_providers(user_requirements or {}), default_providers(self.workspace)

    def tools_for(self, router: Optional[ToolRouter] = None, user_requirements: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        """Skill → tool id for this environment (capabilities + registered adapters). `user_requirements`: this
        request's own requirements, consulted only for an explicit `provider.<skill>=<package>` choice."""
        router = router or self.adapter([])
        explicit, default = self._providers(user_requirements)
        return self.registry.resolve_tools(self.caps.resolve(), router.supports, explicit=explicit, default=default)

    def propose(self, source: str, transcript: Optional[str] = None, profile: Optional[str] = None, min_confidence: Optional[float] = None,
                silence: Optional[Dict[str, Any]] = None, static: bool = False, combine: Optional[Dict[str, Any]] = None, output: Optional[str] = None) -> Dict[str, Any]:
        """ADR-099: cut proposals for one video through video-editing-skill `propose` (retakes from a {words: [...]} transcript; silent / static spans
        measured on the video). Nothing is cut or applied: the proposals document is written to `output` (default <workspace>/proposals/<stem>.proposals.json)
        and returned; the user approves ids, and only those are cut by a later plan (`edit.condense` + `edit.condense.approve`)."""
        if not os.path.isfile(source):
            raise ValueError(f"propose: source not found: {source}")
        roots = sorted({str(Path(p_).resolve().parent) for p_ in [source] + ([transcript] if transcript else [])})
        router = self.adapter(roots)
        ad = router.adapter_for(VIDEO_EDITING_PACKAGE.tools[0].tool_id)
        if ad is None or not hasattr(ad, "propose"):
            raise ValueError("propose needs video-editing-skill (set VIDEO_AGENT_VIDEO_EDITING_DIR or install the `video-editing` command)")
        try:
            doc = ad.propose(source=source if (silence is not None or static) else None, transcript=transcript, profile=profile, min_confidence=min_confidence,
                             silence=silence, static=static, combine=combine)
        except ToolError as e:
            raise ValueError(str(e))
        if not any(i.get("role") == "source" for i in doc.get("inputs") or []):   # a transcript-only document: record which video the user proposed for
            doc["video_agent"] = {"source": str(Path(source).resolve())}
        out = Path(output) if output else Path(self.workspace) / "proposals" / f"{Path(source).stem}.proposals.json"
        if out.resolve().parent == Path(source).resolve().parent and not output:
            raise ValueError("propose: refusing to write next to the source (give --output)")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"path": str(out), "document": doc}

    def retakes(self, source: str, transcript: Optional[str] = None, profile: Optional[str] = None, min_confidence: Optional[float] = None,
                silence: Optional[Dict[str, Any]] = None, static: bool = False, combine: Optional[Dict[str, Any]] = None, output: Optional[str] = None) -> Dict[str, Any]:
        """ADR-160: retake candidates for one video, presented for the user's approval. Every candidate is computed by video-editing-skill `propose` (this
        method is `propose` plus the wording of what the user is asked); nothing is computed here and nothing is cut. Returns the proposals file's path, the
        document, one line per candidate (id, time, label, the quoted words, the Skill's reason and confidence) and the next step: plan with
        --set edit.retakes=<file>, then approve (or reject) each `video.retake` decision."""
        from .agent import retakes as retakes_task
        res = self.propose(source, transcript=transcript, profile=profile, min_confidence=min_confidence, silence=silence, static=static, combine=combine, output=output)
        return {**res, "lines": retakes_task.lines(res["document"]),
                "next": f"show these lines to the user; then: plan {source} --set {retakes_task.KEY}={res['path']} and approve each {retakes_task.SUBJECT} decision the "
                        f"user says yes to (reject the others, then revise); {retakes_task.ONLY_KEY}=p1,p3 puts only some to the user"}

    def selects(self, inputs: List[str], opts: Optional[Dict[str, Any]] = None, output: Optional[str] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        """ADR-124: batch selects. Each clip (a folder or a list, 1-50) is measured by media-analysis-skill (shots, picture, silence, speech) and
        qc-skill inspect (black / frozen frames); rule selects@1 keeps or rejects every shot with its reasons. Nothing is rendered: the selects
        file is written to `output` (default <workspace>/selects/selects.json) and returned with the lines to show the user; after their yes,
        plan the clips with --set edit.selects=<file> and approve the selects.keep decisions."""
        from .agent import selects as sel
        try:
            clips_in = sel.expand_inputs(inputs)
            o = sel.options(opts)
        except sel.SelectsError as e:
            raise ValueError(str(e))
        roots = sorted({str(Path(p_).parent) for p_ in clips_in})
        router = self.adapter(roots)
        ma = router.adapter_for(sel.MA_KINDS["scene_detection"])
        if ma is None or not hasattr(ma, "measure"):
            raise ValueError("selects needs media-analysis-skill (set VIDEO_AGENT_MEDIA_ANALYSIS_DIR or install the `media-analysis` command)")
        qc = router.adapter_for(sel.QC_INSPECT)
        qc = qc if qc is not None and hasattr(qc, "measure") else None
        out = Path(output) if output else Path(self.workspace) / "selects" / "selects.json"
        if not output and any(out.resolve().parent == Path(p_).parent for p_ in clips_in):
            raise ValueError("selects: refusing to write next to the clips (give --output)")
        try:
            clips = [sel.measure_clip(ma, qc, p_, i, timeout=timeout) for i, p_ in enumerate(clips_in)]
        except (sel.SelectsError, ToolError) as e:
            raise ValueError(str(e))
        skills = {"media-analysis": getattr(ma, "version", None), "qc": getattr(qc, "version", None) if qc is not None else None}
        doc = sel.preview(clips, o, skills)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        used = [c["path"] for c in doc["clips"] if c["keep"]]
        return {"path": str(out), "document": doc, "lines": sel.approval_lines(doc), "clips": [c["path"] for c in doc["clips"]],
                "next": (f"show these lines to the user; only after their yes: plan {' '.join(used)} --set {sel.KEY}={out} and approve the {sel.SUBJECT} decision(s)"
                         if used else "no shot is kept: nothing to assemble")}

    def edit_view(self, ir: ProjectIR, ir_path: str, images: Optional[bool] = None, output: Optional[str] = None, max_bytes: Optional[int] = None,
                  pause: Optional[float] = None, image_limit: Optional[int] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        """ADR-143: the edit view of a plan as an Artifact. The view is the plan's own (`analysis.edit_view`, written when the plan asked for
        `edit_view`) or, for a plan that did not, built now from its recorded observations with the limits given here. The contact sheet and the
        shot frames it plans are made with ffmpeg-skill `look` (a failed one is recorded with its reason, never fatal), the document and the images
        are written under <workspace>/edit_views/<view id>/ (or `output`), and the document is registered as an artifact of type EDIT_VIEW whose
        provenance names the plan, the observations and the rule. Reads no media but what `look` is asked to frame; changes nothing in the plan."""
        from .models import Operation, Requirement
        from .tools.skill_process import sha256_file
        d = ir.doc
        analysis = AnalysisResult.from_ir(d)
        view = d["analysis"].get("edit_view")
        given = {k: v for k, v in (("max_bytes", max_bytes), ("pause", pause), ("images", image_limit)) if v is not None}
        if view is None or given:
            rm = requirement_map([Requirement.from_dict(r) for r in d.get("requirements") or []])
            req = edit_view_task.parse_view_requirements(rm) or {}
            view = edit_view_task.build_view(analysis, {**{k: req[k] for k in ("max_bytes", "pause", "images") if k in req}, **given}, analysis_id=None)
        else:
            view = json.loads(json.dumps(view))
        errs = edit_view_task.check_view(view, [o["id"] for o in d["analysis"]["observations"]] or ["-"])
        if errs:
            raise ValueError("; ".join(errs))
        folder = Path(output).parent if output else Path(self.workspace) / "edit_views" / view["id"]
        out = Path(output) if output else folder / f"{view['id']}.edit-view.json"
        store = self.artifact_store()
        store.check_path(str(out))
        folder.mkdir(parents=True, exist_ok=True)
        made: List[Dict[str, Any]] = []
        if images is None or images:
            router = self.adapter(list(d["execution"].get("allowed_inputs") or []))   # the plan's own input roots: the frames are of the source
            explicit, default = self._providers((d["request"].get("args") or {}).get("requirements"))
            look_tool = self.registry.resolve_tools(self.caps.resolve(), router.supports, explicit=explicit, default=default).get("visual_inspection")   # the registry's pick, never a literal
            for rec in view["assets"]:
                asset = d["assets"].get(rec["asset"]) or {}
                src = asset.get("path")
                for img in rec.get("images") or []:
                    row: Dict[str, Any] = {"asset": rec["asset"], "id": img["id"], "kind": img["kind"]}
                    try:
                        if not src or not look_tool:
                            raise ValueError("no tool for visual_inspection (look) is available here" if src else "the asset has no path")
                        target = folder / f"{rec['asset']}_{img['id']}.png"
                        args: Dict[str, Any] = {"input": src, "output": str(target)}
                        if img["kind"] == "sheet":
                            args["tiles"] = img.get("tiles") or "4x3"
                        else:
                            args.update({"at": [f"{float(img['at']):g}"], "width": int(img.get("width") or edit_view_task.FRAME_WIDTH)})
                        res = Executor(router, max_attempts=1, timeout=timeout).run([Operation(tool=look_tool, args=args, inputs=[], outputs=[], kind="transform", id=f"op_view_{rec['asset']}_{img['id']}"[:60])], {})
                        r = res.results[-1] if res.results else None
                        files = [x for x in ((r.data or {}).get("outputs") or [] if r is not None else []) if x and os.path.isfile(x)]
                        if r is None or not r.ok or not files:
                            raise ValueError(((r.stderr_tail if r is not None else "") or "look made no file")[:200])
                        row.update({"file": os.path.relpath(files[0], self.workspace), "sha256": sha256_file(files[0]), "bytes": os.path.getsize(files[0]), **({"at": img["at"]} if "at" in img else {})})
                    except (ValueError, ToolError, OSError) as e:
                        row["error"] = str(e)[:200]
                    made.append(row)
        doc = {**view, "made": {"images": made, "look_tool": look_tool if made else None, "look_version": str(self.adapter([]).version_of(look_tool)) if made and look_tool else None, "at": now_iso()}}
        out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        chk = store.integrity(str(out))
        art = Artifact(path=str(out), type="EDIT_VIEW", hash=chk["sha256"], size=chk["size"], source=sorted({r["asset"] for r in view["assets"]}), generation=1, tool="video-agent/edit_view",
                       tool_version=__version__, project_id=d["project"]["id"], plan_id=d["plan"].get("id", ""), plan_version=ir.version, logical_name=f"{view['id']}_edit_view", format="json",
                       name=out.name, capability_id="edit_view", provider_id="video-agent",
                       provenance={"ir_path": str(ir_path), "plan_hash": d["provenance"].get("plan_hash"), "view_id": view["id"], "rule": view["rule"],
                                   "view_bytes": view["bytes"], "observations": view["provenance"]["observations"], "images": len([m for m in made if "file" in m])})
        art = store.register(art)
        return {"artifact_id": art.id, "path": str(out), "view_id": view["id"], "bytes": view["bytes"], "limit": view["limits"]["max_bytes"],
                "images_made": len([m for m in made if "file" in m]), "images_failed": [{"id": m["id"], "error": m["error"]} for m in made if "error" in m],
                "view": view}

    def self_review(self, ir: ProjectIR, ir_path: str, rounds: Optional[int] = None, level_limit: Optional[float] = None, ai_recommendations: Optional[List[Dict[str, Any]]] = None,
                    ai_model: str = "host-chat", timeout: Optional[float] = None, who: Optional[str] = None, images: bool = True) -> Dict[str, Any]:
        """ADR-144: look at every cut of the render, let the brain judge each one, move the cuts it rejects through a plan revision, render again; at most three
        rounds. Continues from the record in `execution.self_review`, so each call goes as far as it can without a person: it stops at WAITING_FOR_APPROVAL
        (the moved cut points are CONFIRM decisions: approve them, then call again), at WAITING_FOR_AI (the chat model answers the brief it returns:
        pass its answer as `ai_recommendations`), or at a final status: CLEAN (nothing rejected: zero revisions for a clean edit), STOPPED (what stays rejected,
        and why, is listed: nothing the agent can change, or still rejected after the last round), NOT_JUDGED (no AI provider), NOT_REVIEWABLE (no boundary)."""
        from .agent import cut_review as cr
        from .agent import cut_review_run as crr
        from .providers.host import HostProvider
        who = who or "self-review"
        rec = ir.doc["execution"].get("self_review")
        if rec is None:
            rec = {"rule": cr.RULE_VERSION, "max_rounds": min(cr.MAX_ROUNDS, max(0, int(rounds if rounds is not None else cr.MAX_ROUNDS))), "level_limit_db": float(level_limit if level_limit is not None else cr.LEVEL_LIMIT_DEFAULT),
                   "looks": [], "rounds": [], "status": "OPEN"}
        elif rounds is not None or level_limit is not None:
            raise ValueError("this review is under way: its rounds and limit are fixed (they were recorded with its first look)")
        if ir.doc["project"].get("kind") == offload_task.PROJECT_KIND:
            raise ValueError("an offload plan has no cuts to review")
        provider = HostProvider(recommendations=ai_recommendations, model=ai_model) if ai_recommendations is not None else self.provider
        steps: List[str] = []

        def finish(status: str, reason: str = "", **extra: Any) -> Dict[str, Any]:
            rec["status"] = status
            ir.doc["execution"]["self_review"] = rec
            save_ir(ir, ir_path)
            last = rec["looks"][-1] if rec["looks"] else None
            return {"status": status, "reason": reason, "plan_version": ir.version, "looks": len(rec["looks"]), "rounds": len(rec["rounds"]), "max_rounds": rec["max_rounds"],
                    "still_rejected": [b for b in (last or {}).get("boundaries") or [] if b.get("verdict") == "reject"] if status in ("STOPPED", "WAITING_FOR_APPROVAL") else [],
                    "lines": cr.summarise(rec["looks"], status), "steps": steps, **extra}

        for _ in range(2 * cr.MAX_ROUNDS + 4):
            last = rec["looks"][-1] if rec["looks"] else None
            if last is not None and last["plan_version"] == ir.version and last.get("pending_ai") and ai_recommendations is not None:
                # the chat model has answered the brief of the look made for this version: read it, look at nothing again
                req = last.pop("request_cache", None)
                verdicts, dropped = cr.parse_verdicts({"recommendations": ai_recommendations}, [b["id"] for b in last["boundaries"]])
                for b in last["boundaries"]:
                    if b["id"] in verdicts:
                        b.update(verdicts[b["id"]])
                last.update({"pending_ai": False, "dropped": dropped, "ai": {"provider": "host", "model": ai_model}})
                steps.append(f"the chat model's answer was read: {len(verdicts)} verdict(s)")
                ai_recommendations = None
            elif last is None or last["plan_version"] != ir.version:
                pending = ir.pending_confirmations()
                if pending:
                    return finish("WAITING_FOR_APPROVAL", "approve the moved cut points (and the plan), then call again", pending=[d["id"] for d in pending])
                out = self.render(ir, ir_path, who=who, timeout=timeout, resume="last" if rec["looks"] else None)
                steps.append(f"rendered plan v{ir.version}: {out['status']}")
                if out["status"] == "WAITING_FOR_APPROVAL":
                    return finish("WAITING_FOR_APPROVAL", "approve the plan (v2 and later need their own approval), then call again", pending=list(out.get("pending") or []))
                if out["status"] != "COMPLETED":
                    return finish("RENDER_" + out["status"], f"the render of plan v{ir.version} did not complete", render={k: out.get(k) for k in ("status", "error", "blocked", "pending", "rejected") if out.get(k)})
                last = self._cut_look(ir, ir_path, out, rec, provider, images, timeout)
                rec["looks"].append(last)
                ir.doc["execution"]["self_review"] = rec
                save_ir(ir, ir_path)
                steps.append(f"looked at {len(last['boundaries'])} cut(s) of the delivered file ({len(last['not_reviewed'])} not reviewed)")
                if not last["boundaries"]:
                    return finish("NOT_REVIEWABLE", "no cut of this plan can be looked at: " + "; ".join(x["why"] for x in last["not_reviewed"][:3]))
            last = rec["looks"][-1]
            if last.get("pending_ai"):
                return finish("WAITING_FOR_AI", "the chat model answers this brief (intent cut_review, one recommendation per boundary); pass its answer as ai_recommendations", brief=last.get("brief"))
            if last.get("ai_error") or (not last.get("ai") and not any(b.get("verdict") for b in last["boundaries"])):
                return finish("NOT_JUDGED", last.get("ai_error") or "no AI provider is configured: the facts and frames are recorded, nothing was judged")
            rejected = [b for b in last["boundaries"] if b.get("verdict") == "reject"]
            if not rejected:
                return finish("CLEAN", "no boundary is rejected" + (f" (after {len(rec['rounds'])} round(s))" if rec["rounds"] else ": no revision was needed"))
            bmap = {b["id"]: b for b in cr.boundaries(ir.doc)[0]}
            nudges, unfixable = cr.plan_nudges([{"boundary": bmap[b["id"]], "fault": b["fault"], "reason": b.get("reason")} for b in rejected if b["id"] in bmap], ir.doc["analysis"]["observations"],
                                               cr.tried_positions([n for r in rec["rounds"] for n in r["nudges"]]),   # every position any round put a point at
                                               {aid: float(((a.get("technical") or {}).get("duration")) or 0.0) for aid, a in ir.doc["assets"].items()}, len(rec["rounds"]) + 1)
            for u in unfixable:
                b = next(x for x in last["boundaries"] if x["id"] == u["boundary"])
                b["stays"] = u["why"]
            if len(rec["rounds"]) >= rec["max_rounds"]:
                return finish("STOPPED", f"still rejected after round {len(rec['rounds'])}: " + "; ".join(f"{b['id']} {b['fault']}" + (f" ({b['stays']})" if b.get("stays") else "") for b in rejected))
            if not nudges:
                return finish("STOPPED", "nothing rejected is something the agent can change: " + "; ".join(f"{u['boundary']} {u['fault']}: {u['why']}" for u in unfixable))
            for nu in nudges:
                b = next(x for x in last["boundaries"] if x["id"] == nu["boundary"])
                b.setdefault("fix", f"{nu['role']} point {nu['from']:.3f}s -> {nu['to']:.3f}s ({nu['kind']})")
            old_nudges = ((ir.doc["request"].get("args") or {}).get("review") or {}).get("nudges") or []
            fb = f"self-review round {len(rec['rounds']) + 1}: " + "; ".join(f"{b['id']} {b['fault']}: {b.get('reason') or '-'}" for b in rejected)[:900]
            res = self.revise(ir, ir_path, feedback=fb, who=who, review_nudges=cr.merge_nudges(old_nudges, nudges), relative=False)   # the AI's reasons are not the person's words (ADR-181)
            if not res.get("created"):
                return finish("STOPPED", "the revision with the moved cut points changed nothing in the plan: " + str(res.get("reason") or ""))
            rec["rounds"].append({"round": len(rec["rounds"]) + 1, "from_version": last["plan_version"], "to_version": res["version"], "nudges": nudges, "unfixable": unfixable, "feedback": fb[:300]})
            steps.append(f"round {len(rec['rounds'])}: {len(nudges)} cut point(s) moved in plan v{res['version']} (waiting for approval)")
            ir.doc["execution"]["self_review"] = rec
            save_ir(ir, ir_path)
        return finish("STOPPED", "the review did not settle")

    def _cut_look(self, ir: ProjectIR, ir_path: str, out: Dict[str, Any], rec: Dict[str, Any], provider: Any, images: bool, timeout: Optional[float]) -> Dict[str, Any]:
        """One look at a render: the boundaries of its plan on the delivered file, their facts, frames and qc checks, and the brain's verdicts (or its brief)."""
        from .agent import cut_review as cr
        from .agent import cut_review_run as crr
        from .agent.edit_view import EditViewError
        d = ir.doc
        bds, skipped = cr.boundaries(d)
        paths = crr.deliverables(d, out.get("artifacts") or [])
        look_no = len(rec["looks"])
        router = self.adapter([])
        caps = self.caps.resolve()
        explicit, default = self._providers((d["request"].get("args") or {}).get("requirements"))
        tools = self.registry.resolve_tools(caps, router.supports, explicit=explicit, default=default)
        folder = Path(self.workspace) / "reviews" / d["project"]["id"] / f"look{look_no}"
        by_subject: Dict[str, List[Dict[str, Any]]] = {}
        for b in bds:
            by_subject.setdefault(b["subject"], []).append(b)
        frames: Dict[str, List[Dict[str, Any]]] = {}
        qc: Dict[str, Dict[str, Any]] = {}
        for subject, bs in by_subject.items():
            path = paths.get(subject)
            if path is None:
                skipped.append({"subject": subject, "why": "no delivered video of this subject was found among the render's artifacts"})
                bs[:] = []
                continue
            if images:
                frames.update(crr.take_frames(router, Executor, tools.get("visual_inspection"), self.workspace, folder, path, bs, timeout))
            qc.update(crr.qc_checks(router, tools, path, bs, rec["level_limit_db"]))
        bds = [b for b in bds if b["subject"] in paths]
        obs = d["analysis"]["observations"]
        rows: List[Dict[str, Any]] = []
        for b in bds:
            f = cr.facts(b, obs)
            f["frames"] = [{k: v for k, v in fr.items()} for fr in frames.get(b["id"], [])]
            f["qc"] = qc.get(b["id"]) or {"level": None, "cut": None}
            rows.append(f)
        view = d["analysis"].get("edit_view")
        if view is None:
            try:
                view = edit_view_task.build_view(AnalysisResult.from_ir(d), {})
            except EditViewError:
                view = None
        look: Dict[str, Any] = {"look": look_no, "plan_version": ir.version, "job_id": (out.get("job") or {}).get("id"), "boundaries": rows, "not_reviewed": skipped, "view_id": (view or {}).get("id"),
                                "ai": None}
        if not rows:
            return look
        self._ai_calls = list(d["provenance"].get("ai_calls") or [])
        req = crr.build_request(look_no, rows, skipped, view, rec["level_limit_db"], self.workspace)
        if provider is None or not provider.available():
            look["ai_error"] = "no AI provider is configured"
        elif getattr(provider, "name", "") == "host" and getattr(provider, "recommendations", None) is None:
            look.update({"pending_ai": True, "brief": {"task_type": req.task_type, "result_shape": req.schema, "inputs": req.inputs, "context": req.context,
                                                       "next": "answer with one cut_review recommendation per boundary, then call self_review again with ai_recommendations"}})
        else:
            ans = crr.ask_brain(provider, self._ai_calls, req, [b["id"] for b in rows], budget=cr.MAX_ROUNDS + 1)
            d["provenance"]["ai_calls"] = list(self._ai_calls)
            look.update({"ai": ans["ai"], "dropped": ans["dropped"]})
            if ans["error"]:
                look["ai_error"] = ans["error"]
            for r in rows:
                if r["id"] in ans["verdicts"]:
                    r.update(ans["verdicts"][r["id"]])
        return look

    def transcript_edit(self, source: str, transcript: str, mode: str, words: Optional[List[List[int]]] = None, segments: Optional[List[str]] = None,
                        overlap: str = "refuse", subtitles: Optional[List[str]] = None, output: Optional[str] = None, silence: bool = True) -> Dict[str, Any]:
        """ADR-123: preview a transcript edit. transcription-skill `select` turns the user's selection into removed spans with their gaps, then
        video-editing-skill `ripple` places each cut on silence and on a frame and writes the EDL and the retimed transcript / subtitles (a
        preview). Nothing is cut: the transcript-edit file is written to `output` (default <workspace>/transcript_edits/<stem>.transcript-edit.json)
        and returned with the lines to show the user; after their yes, plan with --set edit.transcript_edit=<file> and approve the decision."""
        for what, p_ in (("source", source), ("transcript", transcript), *(("subtitles", s_) for s_ in subtitles or [])):
            if not os.path.isfile(p_):
                raise ValueError(f"transcript-edit: {what} not found: {p_}")
        if mode not in transcript_edit_task.MODES:
            raise ValueError("transcript-edit: choose what to remove or what to keep")
        if words is None and segments is None:
            raise ValueError("transcript-edit: name the words (index ranges) and / or the sentences (segment ids)")
        try:
            tr_doc = json.loads(Path(transcript).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ValueError(f"transcript-edit: cannot read the transcript: {e}")
        roots = sorted({str(Path(p_).resolve().parent) for p_ in [source, transcript] + list(subtitles or [])})
        router = self.adapter(roots)
        tr_ad = router.adapter_for(TRANSCRIBE_TOOL)
        ve_ad = router.adapter_for(VIDEO_EDITING_PACKAGE.tools[0].tool_id)
        if tr_ad is None or not hasattr(tr_ad, "select"):
            raise ValueError("transcript-edit needs transcription-skill (set VIDEO_AGENT_TRANSCRIPTION_DIR or install the `transcription` command)")
        if ve_ad is None or not hasattr(ve_ad, "ripple"):
            raise ValueError("transcript-edit needs video-editing-skill (set VIDEO_AGENT_VIDEO_EDITING_DIR or install the `video-editing` command)")
        stem = Path(source).stem
        out = Path(output) if output else Path(self.workspace) / "transcript_edits" / f"{stem}.transcript-edit.json"
        if out.resolve().parent == Path(source).resolve().parent and not output:
            raise ValueError("transcript-edit: refusing to write next to the source (give --output)")
        rel = f"transcript_edits/{stem}.preview"
        outputs: Dict[str, Any] = {"edl": f"{rel}/{stem}.ripple-edl.json", "transcript": f"{rel}/{Path(transcript).stem}.rippled.json",
                                   "video": f"{rel}/{stem}.rippled{Path(source).suffix.lower() if Path(source).suffix.lower() in ('.mp4', '.mov', '.mkv') else '.mp4'}"}
        if subtitles:
            outputs["subtitles"] = [f"{rel}/{Path(s_).stem}.rippled{Path(s_).suffix.lower()}" for s_ in subtitles]
        try:
            sel = tr_ad.select(tr_doc, mode, words=words, segments=segments, overlap=overlap)
            rip = ve_ad.ripple(source, selection=sel, transcript=transcript, subtitles=list(subtitles or []), outputs=outputs,
                               silence=None if silence else False, overwrite=True)
        except ToolError as e:
            raise ValueError(str(e))
        doc = transcript_edit_task.build_document(source, transcript, list(subtitles or []), sel, rip)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"path": str(out), "document": doc, "lines": transcript_edit_task.approval_lines(doc),
                "next": f"show these lines to the user; only after their yes: plan {source} --set {transcript_edit_task.KEY}={out} and approve the "
                        f"{transcript_edit_task.SUBJECT} decision"}

    def _retime_transcript_edits(self, ir: ProjectIR, adapter: Any, job: Any) -> Optional[Dict[str, Any]]:
        """ADR-123: after the render, the transcript (and subtitles) of each approved transcript edit retimed by video-editing-skill `ripple`
        to the cuts the plan actually made on that source (the trim's kept ranges, every cut, not only the selection). A programme that is not
        that source's timeline after the cut is reported, not retimed. Never fails the job."""
        decs = [d for d in ir.doc.get("decisions") or [] if d.get("subject") == transcript_edit_task.SUBJECT and d.get("type") == "TRANSFORM"
                and d.get("status") != "REJECTED"]
        if not decs:
            return None
        res: Dict[str, Any] = {"rule": transcript_edit_task.RIPPLE_RULE, "items": [], "warnings": []}
        ve_ad = adapter.adapter_for(VIDEO_EDITING_PACKAGE.tools[0].tool_id) if hasattr(adapter, "adapter_for") else None
        for d in decs:
            p_ = d.get("params") or {}
            trim, why = transcript_edit_task.retime_target(ir.doc, d)
            if why is not None or ve_ad is None or not hasattr(ve_ad, "ripple"):
                res["warnings"].append(f"{d['id']}: not retimed: {why or 'video-editing-skill is not available'}")
                continue
            assets = ir.doc.get("assets") or {}
            asset = (assets.get(p_.get("asset_id")) if isinstance(assets, dict) else next((a for a in assets if a.get("id") == p_.get("asset_id")), None)) or {}
            dur = float((asset.get("technical") or {}).get("duration") or 0.0)
            pic = float((p_.get("summary") or {}).get("duration_before") or 0.0)   # the picture's own length (frames), which the sound can exceed
            dur = min(dur, pic) if pic > 0 else dur
            spans = transcript_edit_task.removed_ranges(trim.get("keep") or [], dur, p_.get("rate"))
            if not spans:
                res["warnings"].append(f"{d['id']}: the trim keeps the whole source; nothing to retime")
                continue
            rel = os.path.relpath(str(job.dir / "transcript_edit"), ve_ad.workspace) if getattr(ve_ad, "workspace", None) else None
            if rel is None or rel.startswith(".."):
                res["warnings"].append(f"{d['id']}: the job directory is outside video-editing-skill's workspace; not retimed")
                continue
            tr = p_["transcript"]["path"]
            subs = [s_["path"] for s_ in p_.get("subtitles") or []]
            outputs: Dict[str, Any] = {"edl": f"{rel}/{p_['asset_id']}.ripple-edl.json", "transcript": f"{rel}/{Path(tr).stem}.rippled.json"}
            if subs:
                outputs["subtitles"] = [f"{rel}/{Path(s_).stem}.rippled{Path(s_).suffix.lower()}" for s_ in subs]
            try:
                rip = ve_ad.ripple(p_["source"]["path"], spans=spans, transcript=tr, subtitles=subs, outputs=outputs, silence=False, overwrite=True)
            except ToolError as e:
                res["warnings"].append(f"{d['id']}: retiming failed: {str(e)[:300]}")
                continue
            res["items"].append({"decision": d["id"], "asset_id": p_["asset_id"], "edl": rip.get("edl"), "transcript": rip.get("transcript"),
                                 "subtitles": rip.get("subtitles"), "removed": rip.get("removed"), "record": rip.get("record"),
                                 "cuts": len(rip.get("cuts") or []), "selected_cuts": len(p_.get("cuts") or [])})
        return res

    def skills(self) -> List[Dict[str, Any]]:
        return self.registry.availability(self.caps.resolve(), self.adapter([]).supports, default=default_providers(self.workspace))

    def handoffs(self, ir: ProjectIR) -> List[Dict[str, Any]]:
        """Plan steps no installed skill can execute here (ADR-051). Each names the job, why no tool was selected and which
        packages would do it, so the chat model the agent runs in can tell the user, install the skill, or do the step
        with what it has -- outside the OS: the agent never runs, records or verifies a handoff as its own work."""
        caps, supports = self.caps.resolve(), self.adapter([]).supports
        out = []
        for st in ir.doc["plan"]["steps"]:
            if st.get("tool") or st.get("skill") not in self.registry.names():
                continue
            spec = self.registry.get(st["skill"])
            _, reason = self.registry.select_tool(spec.name, caps, supports)
            pkgs = sorted({t.split("/", 1)[0] for t in spec.tools})
            # ADR-057: repository and install commands from the ecosystem snapshot (skills/ecosystem.py), not a guessed `-skill` suffix
            install = list(dict.fromkeys(c for p in pkgs for c in install_commands(p)))
            h = {"step": st["id"], "skill": spec.name, "job": spec.description, "inputs": st.get("inputs", []), "params": st.get("params", {}),
                 "reason": reason, "provided_by": pkgs, "repositories": [repository(p) for p in pkgs],
                 "packages": [component(p).to_dict() if component(p) else {"package": p, "repository": repository(p)} for p in pkgs],
                 "install": install}
            req = handoff_request(spec.name, st.get("params") or {})   # ADR-080: the pinned Skill's tool, its arguments and where the output goes next
            if req is not None:
                h["contract"] = req
            out.append(h)
        return out

    def packages(self) -> List[Dict[str, Any]]:
        """Skill packages known to this codebase and whether they are usable here (ecosystem view for `video-agent skills`)."""
        router = self.adapter([])
        return self.registry.package_availability(self.caps.resolve(), router.supports, {a.name: str(getattr(a, "version", "")) for a in router.adapters})

    def check_provides(self) -> List[ProvidesFinding]:
        """Read-only provides/Capability consumption diagnostic (`video-agent skills --check-provides`,
        `skills/diagnostics.py`). For every registered Skill package: does its Capability Contract's
        `provides[]` match what this Agent's own package declares, and what a production SkillSpec
        consumes? A package that is not currently installed here (no live contract) reports UNKNOWN,
        never a guess. Purely additive: never calls `SkillRegistry.select_tool()` and never touches the
        execution path."""
        router = self.adapter([])
        contracts = {a.name: getattr(a, "contract", None) for a in router.adapters}
        return check_all(self.registry.packages(), contracts, self.registry.all())

    def _check_provider_requirements(self, user_requirements: Dict[str, Any]) -> None:
        """A `provider.<skill>=<package>` requirement is validated against the registry's own skill names right
        away: an unknown skill name would otherwise resolve to nothing and silently apply to no real skill,
        indistinguishable from a correct choice that just happens not to collide."""
        bad = sorted(name for name in explicit_providers(user_requirements) if name not in self.registry.names())
        if bad:
            raise ValueError(f"unknown skill name(s) in provider.<skill> requirement(s): {', '.join(bad)}; known skills: {', '.join(self.registry.names())}")

    def require_tools(self, tools: Dict[str, str], needed: List[str], router: ToolRouter, user_requirements: Optional[Dict[str, Any]] = None) -> None:
        """Fail early with the registry's reason when a skill this command depends on has no executable tool here."""
        missing = [n for n in needed if n not in tools]
        if missing:
            explicit, default = self._providers(user_requirements)
            reasons = "; ".join(f"{n}: {self.registry.select_tool(n, self.caps.resolve(), router.supports, explicit=explicit.get(n), default=default.get(n))[1]}" for n in missing)
            raise RuntimeError(f"required skill(s) unavailable — {reasons}. Run `video-agent doctor` / `video-agent skills`.")

    def tool_versions(self) -> Dict[str, str]:
        """Adapter name (tool id prefix) → version, for every registered adapter, plus ffmpeg and the agent itself."""
        caps = self.caps.resolve()
        out = {"ffmpeg": caps["ffmpeg"].detail if caps["ffmpeg"].status == "AVAILABLE" else "missing", "video-agent": __version__}
        for a in self.adapter([]).adapters:
            out[a.name] = str(getattr(a, "version", "?"))
        if caps["ffmpeg-skill"].status == "AVAILABLE":
            out["ffmpeg-skill"] = str(caps["ffmpeg-skill"].evidence.get("version", out.get("ffmpeg-skill", "?")))
        return out

    # ---- lifecycle
    def analyze(self, inputs: List[str], profile_name: str = "generic", request_text: str = "", user_requirements: Optional[Dict[str, Any]] = None, hash_sources: bool = True,
                strategy: Optional[str] = None, cache_policy: Optional[str] = None, use_cache: bool = True, kinds: Optional[List[str]] = None,
                params: Optional[Dict[str, Any]] = None, allowed_inputs: Optional[List[str]] = None, ingest_records: Optional[Dict[str, IngestRecord]] = None):
        """params: typed per-kind parameters (e.g. transcript: language / model / offline) merged into the AnalysisRequest;
        allowed_inputs: input roots for the measurement Skills' path policy (default: the inputs' own directories);
        ingest_records: provenance for any input the caller downloaded from a URL (cli.py's `_resolve_url_inputs`,
        issue #50 Task 1), keyed by the resolved local path -- recorded as an OBSERVED Observation on that asset,
        never treated differently by anything below this point."""
        profile = load_profile(profile_name)
        rules = resolve_rules(SYSTEM_CONSTRAINTS + profile.rules + _request_rules(user_requirements or {}))
        adapter = self.adapter(list(allowed_inputs) if allowed_inputs else [str(Path(p).resolve().parent) for p in inputs])
        tools = self.tools_for(adapter, user_requirements)
        self.require_tools(tools, ["media_probe", "silence_analysis", "loudness_analysis"] + [ANALYSIS_KINDS[k]["skill"] for k in (kinds or []) if k in ANALYSIS_KINDS and k not in CORE_KINDS], adapter, user_requirements)
        req = self.analysis_request(inputs, rules, request_text, user_requirements, profile, hash_sources, strategy=strategy, cache_policy=cache_policy, kinds=kinds, params=params)
        analyzer = MediaAnalyzer(adapter, tools=tools, silence_threshold_db=float(rules.get("silence.threshold_db", -40)), hash_sources=hash_sources,
                                 cache_dir=self.workspace if use_cache else None, work_dir=self.workspace)
        analysis = analyzer.run(req)
        if ingest_records:
            by_path = {str(Path(a.path).resolve()): a for a in analysis.assets}
            for local_path, record in ingest_records.items():
                asset = by_path.get(str(Path(local_path).resolve()))
                if asset:
                    analysis.observations.append(record.observation(asset.id))
        return profile, rules, analysis

    def analysis_request(self, inputs: List[str], rules, request_text: str, user_requirements, profile, hash_sources: bool = True,
                         strategy: Optional[str] = None, cache_policy: Optional[str] = None, kinds: Optional[List[str]] = None, params: Optional[Dict[str, Any]] = None) -> AnalysisRequest:
        """What to observe is decided here (system / policy / requirements), never by an AI provider:
        strategy from `analysis.strategy` (policy or `--set analysis.strategy=`), kinds from the requirements under TARGETED,
        budget from `analysis.budget.*` (only enforceable items; others are refused), parameters from policy."""
        strat = strategy or (user_requirements or {}).get("analysis.strategy") or rules.get("analysis.strategy") or "FULL"
        strat = normalize_strategy(strat)
        reqs = extract_requirements(Request(raw=request_text, args={"inputs": inputs, "profile": profile.name, "requirements": user_requirements or {}}), profile, rules)
        base = targeted_kinds(reqs) if strat == "TARGETED" else list(CORE_KINDS)
        extra = [k for k in (kinds or []) if k not in base]   # explicitly requested measurements (system / user), never chosen by an AI
        kinds = base + extra
        p: Dict[str, Any] = {"threshold_db": float(rules.get("silence.threshold_db", -40)), "min_silence": 0.5, **{k: v for k, v in (params or {}).items() if v is not None}}
        if "sync" in kinds:
            p.setdefault("min_confidence", float(rules.get("sync.min_confidence", SYNC_MIN_CONFIDENCE_DEFAULT)))   # policy or the explicit default (ADR-035)
        return AnalysisRequest(inputs=list(inputs), kinds=kinds, strategy=strat, budget=AnalysisBudget.from_rules(rules),
                               cache_policy=cache_policy or ("only" if strat == "CACHED_ONLY" else "use"), params=p, hash_sources=hash_sources)

    def plan(self, inputs: List[str], profile_name: str = "generic", request_text: str = "", user_requirements: Optional[Dict[str, Any]] = None,
             project_name: Optional[str] = None, hash_sources: bool = True, strategy: Optional[str] = None, use_cache: bool = True,
             kinds: Optional[List[str]] = None, params: Optional[Dict[str, Any]] = None, ingest_records: Optional[Dict[str, IngestRecord]] = None,
             brief: str = "", brief_answer: Any = None, ai_model: str = "host-chat", channel: Optional[str] = None, use_preferences: bool = True,
             entity_project: Optional[str] = None, use_entities: bool = True, chunk_seconds: Optional[float] = None) -> ProjectIR:
        """chunk_seconds (ADR-135): None renders a programme of 30 min or more in 600 s chunks, 0 never chunks, a number chunks at that length.
        brief (ADR-061): the user's brief in their own words, read into `--set` keys by the AI provider (or the chat model's
        answer `brief_answer`, host provider) or, with neither, by the rule-based reader; explicit `user_requirements` win.
        channel / use_preferences (ADR-111): the project's channel (brand / series) and whether the global and channel preference
        stores' current rules apply (under the brief and explicit keys); the versions used are recorded in request.args.preferences.
        entity_project / use_entities (ADR-128): the entity memory's project store (default: the channel) on top of the global one, and whether
        the plan applies it; what it applied is recorded in request.args.entities and shown in the plan summary."""
        explicit = dict(user_requirements or {})
        _check_requirement_keys(explicit if explicit.get(ytp_task.KEY) is not None or not ytp_task.PHRASE.search(request_text or "") else dict(explicit, **{ytp_task.KEY: True}))   # ADR-171: the pass's phrase counts
        self._check_provider_requirements(explicit)
        if mic_task.requested(explicit):   # ADR-134: recorded as used (absolute paths, ids, roles), so a revision reads the same microphones from anywhere
            explicit[mic_task.MICS_KEY] = mic_task.parse_microphones(explicit[mic_task.MICS_KEY])
        chunk_seconds = chunks_task.check_chunk_seconds(chunk_seconds)   # ADR-135: refused before any analysis
        self._ai_calls = []   # provenance.ai_calls of this project: the brief's call (if any) and the recommendation call share the budget
        brief_record = self.extract_brief(brief, explicit, profile_name, answer=brief_answer, ai_model=ai_model) if (brief or "").strip() else None
        user_requirements = {**brief_task.values_of(brief_record), **explicit}   # explicit wins (ADR-061)
        channel_id = prefs_task.check_channel(channel) if channel is not None else None
        prefs = prefs_task.snapshot(self.workspace, channel_id) if use_preferences else None
        if prefs is not None and not channel_id and not any(s_["version"] for s_ in prefs["stores"]):
            prefs = None   # nothing stored and no channel: nothing to record
        if prefs is not None:
            stored = {k: v for k, v in prefs["values"].items() if k not in user_requirements}
            bad = sorted(k for k in stored if k not in BRIEF_REQUIREMENT_KEYS)
            try:
                if bad:
                    raise ValueError(f"key(s) {', '.join(bad)} cannot be a stored preference")
                _check_requirement_keys({**stored, **user_requirements})
            except ValueError as e:
                used = ", ".join("%s@v%s" % (s_["store"], s_["version"]) for s_ in prefs["stores"])
                raise ValueError(f"the stored preferences ({used}) "
                                 f"do not fit this request: {e}; plan with --no-preferences or roll the store back (video-agent preferences rollback)")
            prefs["applied"] = sorted(stored)
            user_requirements = {**stored, **user_requirements}   # ADR-111: global < channel < brief < explicit
        ent_rec = self._entity_record(user_requirements, entity_project or channel_id, use_entities)   # ADR-128: None when the stores are empty
        if ent_rec is not None:
            user_requirements = entities_task.requirement_values(ent_rec, user_requirements)
            _check_requirement_keys(user_requirements)   # the values the entity memory supplied pass the same gate
        if ent_rec is not None and mic_task.requested(user_requirements):
            user_requirements = self._entity_microphones(ent_rec, user_requirements)   # ADR-134: a microphone's speaker in the entity memory's spelling
        mic_groups = self._microphone_groups(inputs, user_requirements)
        qc_checks_task.parse_qc_check_requirements(user_requirements)   # ADR-112: the stinger / loop-seam checks with something to check, before any analysis
        if _subtitles_requested(user_requirements or {}) and "transcript" not in (kinds or []):
            kinds = list(kinds or []) + ["transcript"]   # the cues come from a recognised transcript (ADR-031): the measurement a requirement needs, chosen by the system
        if (user_requirements or {}).get("subtitle.caption_profile") is not None and _subtitles_requested(user_requirements or {}):
            params = dict(params or {}, word_timestamps=True)   # ADR-101: shorts captions split cues by recognised word timings, measured for the requirement
        if verify_task.parse_verify_requirements(user_requirements or {}):
            # ADR-110: what the delivered file is compared with after the render: the source's words with their timings, measured for the requirement
            kinds = list(kinds or []) + ([] if "transcript" in (kinds or []) else ["transcript"])
            params = dict(params or {}, word_timestamps=True)
        if chapters_task.requested(user_requirements or {}) and "transcript" not in (kinds or []):
            kinds = list(kinds or []) + ["transcript"]   # ADR-137: the AI reads the transcript's segments to name where the topic changes
        if shorts_task.requested(user_requirements or {}):
            # ADR-138: the AI names clips by transcript segments; media-analysis-skill's highlight signals go along when a tool can measure them
            kinds = list(kinds or []) + ([] if "transcript" in (kinds or []) else ["transcript"])
            if "highlight_analysis" in self.tools_for(None, user_requirements) and "highlight_signals" not in kinds:
                kinds = kinds + ["highlight_signals"]
        if word_cut_task.requested(user_requirements or {}):
            # ADR-109: the AI names words to keep / cut by their number in a transcript with word timings, measured for the requirement
            kinds = list(kinds or []) + ([] if "transcript" in (kinds or []) else ["transcript"])
            params = dict(params or {}, word_timestamps=True)
        if semantic_task.requested(user_requirements or {}) or edit_view_task.requested(user_requirements or {}):
            # ADR-142: the AI names off-topic / repeated / flubbed words by their number in a transcript with word timings, measured for the requirement
            # ADR-143: the view packs a transcript with word timings (the numbering the AI names cuts by); shots / speech regions / speaker turns are in it only when measured
            kinds = list(kinds or []) + ([] if "transcript" in (kinds or []) else ["transcript"])
            params = dict(params or {}, word_timestamps=True)
        if (user_requirements or {}).get("remotion.words") == "transcript" or ytp_task.wants_emphasis(user_requirements or {}, request_text or "") \
                or ytp_task.wants_sfx(user_requirements or {}, request_text or ""):
            # ADR-171: Emphasis draws each word at the time the speech engine measured it: a transcript with word timestamps, measured for the requirement
            # ADR-177: the sound effects of the pass go on the numbers at their word times
            kinds = list(kinds or []) + ([] if "transcript" in (kinds or []) else ["transcript"])
            params = dict(params or {}, word_timestamps=True)
        if _filler_removal_requested(user_requirements or {}):
            # ADR-072: filler words are removed at recognised word timings: a transcript with word timestamps, chosen by the system for the requirement
            kinds = list(kinds or []) + ([] if "transcript" in (kinds or []) else ["transcript"])
            params = dict(params or {}, word_timestamps=True)
        tk = thumbnail_faces_kinds(user_requirements or {})
        if tk is not None and "face_attributes" in self.tools_for(None, user_requirements):
            # ADR-104: the thumbnail frame by faces -- detection-skill's faces with attributes, then thumbnail-skill's ranking of them; without a runnable
            # tool the thumbnail decision BLOCKs on the missing capability
            kinds = list(kinds or []) + [k for k in tk[0] if k not in (kinds or [])]
            params = dict(params or {}, **tk[1])
        fk = face_kind(user_requirements or {})
        if fk is not None and "face_detection" in self.tools_for(None, user_requirements):
            # ADR-090: the faces to blur, measured for the requirement (edit.redact_faces); without a runnable tool the plan hands the measurement off
            kinds = list(kinds or []) + ([] if fk[0] in (kinds or []) else [fk[0]])
            params = dict(params or {}, **fk[1])
        if fk is None and pip_task.wants(user_requirements or {}, request_text or "") and "face_detection" in self.tools_for(None, user_requirements):
            # ADR-179: the YouTube pass's punch-in zooms on the face box measured here (detection-skill faces + tracks, sampled every second: it finds the speaker, it does not hide one)
            kinds = list(kinds or []) + ([] if "face_tracks" in (kinds or []) else ["face_tracks"])
            params = dict(params or {}, every=pip_task.SAMPLE_EVERY)
        sk = speaker_kind(user_requirements or {})
        if sk is not None and "speaker_diarization" in self.tools_for(None, user_requirements):
            # ADR-086: anonymous speaker turns, asked for explicitly (speakers.diarize); without a runnable tool the plan hands the measurement off
            kinds = list(kinds or []) + ([] if sk[0] in (kinds or []) else [sk[0]])
            params = dict(params or {}, **sk[1])
            if speaker_assign_requested(user_requirements or {}):
                # ADR-096: speaker ids end to end -- the transcript is measured too, and transcribe merges this asset's turns into it
                kinds = kinds + ([] if "transcript" in kinds else ["transcript"])
                params = dict(params, speaker_merge=True)
        mk = measurements_task.requested_kinds(user_requirements or {})
        if mk:
            # roadmap step 33 (ADR-090 addendum 1, ADR-103 addendum 1): text on screen, the shot table, speech regions, each asked for by name; a measurement
            # with no runnable tool here is handed off instead (decide_measurement_handoffs)
            runnable = self.tools_for(None, user_requirements)
            for skill_name, (kind_name, kparams) in mk.items():
                if skill_name in runnable:
                    if kind_name == "transcript_hits":   # the phrase is searched in the transcript measured for the same input
                        kinds = list(kinds or []) + ([] if "transcript" in (kinds or []) else ["transcript"])
                    kinds = list(kinds or []) + ([] if kind_name in (kinds or []) else [kind_name])
                    params = dict(params or {}, **kparams)
        allowed: Optional[List[str]] = None
        sl = slide_kind(user_requirements or {})
        if sl is not None and "slide_sync" in self.tools_for(None, user_requirements):
            # ADR-091: the slide timeline (and the deck's pages), asked for explicitly (slides.detect); without a runnable tool the plan hands it off
            kinds = list(kinds or []) + ([] if sl[0] in (kinds or []) else [sl[0]])
            params = dict(params or {}, **sl[1])
            if sl[1].get("deck"):   # the deck is read by the Skill: its directory joins the analysis roots, its content the cache key
                from .tools.skill_process import sha256_file
                params["deck_sha256"] = sha256_file(sl[1]["deck"])
                allowed = [str(Path(p).resolve().parent) for p in inputs] + [str(Path(sl[1]["deck"]).resolve().parent)]
        takes = _takes_requested(user_requirements or {})
        if takes is not None:   # ADR-053: takes are grouped by what is said in them; a named music bed's beat grid is measured on that input only
            kinds = list(kinds or []) + [k for k in ("transcript",) + ((BEAT_KIND,) if takes["music"] is not None else ()) if k not in (kinds or [])]
            if takes["music"] is not None:
                params = dict(params or {}, beat_input=takes["music"])
        topts = transcribe_task.parse_transcribe_requirements(explicit)   # ADR-113: explicit --set only (never a brief's or a stored preference's)
        t_record = self._check_transcribe_options(inputs, topts, kinds or [], params or {}, allowed, user_requirements) if topts else None
        if topts:
            params = dict(params or {}, **topts)   # the transcript kind's parameters (media/analysis.py): no other kind reads them
        if ent_rec is not None and "transcript" in (kinds or []):   # ADR-128: the names to transcription-skill's own domain_vocabulary / corrections
            params = self._entity_transcription(ent_rec, inputs, allowed, dict(params or {}), user_requirements)
        if mic_groups:
            files = [m_["path"] for g in mic_groups.values() for m_ in g if "path" in m_]
            if files:   # ADR-134: the microphone files are read by the Skills too: their directories join the analysis roots
                allowed = sorted(set(list(allowed or [str(Path(p_).resolve().parent) for p_ in inputs]) + [str(Path(f).resolve().parent) for f in files]))
            by_mic = {k: g for k, g in mic_groups.items() if sum(1 for m_ in g if m_["role"] in mic_task.MIXED_ROLES) >= 2}
            if by_mic and "transcript" in (kinds or []):   # a clip with 2+ speakers' microphones is transcribed by microphone (transcription/microphones)
                params = dict(params or {}, microphones=by_mic)
        profile, rules, analysis = self.analyze(inputs, profile_name, request_text, user_requirements, hash_sources, strategy=strategy, use_cache=use_cache, kinds=kinds, params=params,
                                                ingest_records=ingest_records, allowed_inputs=allowed)
        request = Request(raw=request_text, args={"inputs": inputs, "profile": profile_name, "requirements": explicit, **({"brief": brief_record} if brief_record else {}),
                                                   **({"preferences": prefs} if prefs is not None else {}), **({"entities": ent_rec} if ent_rec is not None else {}),
                                                   **({"chunk_seconds": chunk_seconds} if chunk_seconds is not None else {})})
        ir = ProjectIR.new(project_name or Path(inputs[0]).stem, {"name": profile.name, "version": profile.version, "chain": profile.chain}, self.workspace)
        if channel_id:
            ir.doc["project"]["channel_id"] = channel_id   # ADR-111: the channel / brand / series the channel-scoped preferences belong to
        self._fill(ir, request, profile, rules, analysis, plan_version=1)
        if t_record is not None:   # ADR-113: written only when the options were given, so an unchanged request records nothing new
            t_record["measured"] = transcribe_task.measured([r for a in analysis.analyses for r in a.get("rows") or []], analysis.observations, topts)
            ir.doc["provenance"]["transcription_options"] = t_record
            ir.finalize_hash()
        if ent_rec is not None:   # ADR-128: every use of the entity memory, in the plan's own words
            ir.doc["plan"]["summary"] += entities_task.summary_lines(ent_rec)
            ir.finalize_hash()
        return ir

    @staticmethod
    def _microphone_groups(inputs: List[str], reqs: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
        """ADR-134: the declared microphones by the input they belong to (absolute path): `clip` names it, else the only input. With several
        inputs and no `clip` they are not grouped here (the decision blocks on it after the probe)."""
        if not mic_task.requested(reqs):
            return {}
        mics = mic_task.parse_microphones(reqs[mic_task.MICS_KEY])
        paths = [str(Path(p_).resolve()) for p_ in inputs]
        out: Dict[str, List[Dict[str, Any]]] = {}
        for m_ in mics:
            want = m_.get("clip")
            hits = [p_ for p_ in paths if not want or os.path.realpath(p_) == os.path.realpath(os.path.abspath(want)) or os.path.basename(p_) == os.path.basename(want)]
            if len(hits) == 1:
                out.setdefault(hits[0], []).append(m_)
        return out

    @staticmethod
    def _entity_microphones(rec: Dict[str, Any], reqs: Dict[str, Any]) -> Dict[str, Any]:
        """ADR-134: a microphone whose speaker (or name) is a person in the entity memory is shown and transcribed in that entity's spelling."""
        mics = mic_task.parse_microphones(reqs[mic_task.MICS_KEY])
        new, used = [], []
        for m_ in mics:
            e = entities_task.find(rec["entities"], m_.get("speaker") or m_["name"])
            if e is not None and e.get("type") == "person" and m_.get("speaker") != e["canonical"]:
                new.append(dict(m_, speaker=e["canonical"]))
                used.append(e["id"])
            else:
                new.append(m_)
        if not used:
            return reqs
        rec.setdefault("rewrites", {})[mic_task.MICS_KEY] = {"from": reqs[mic_task.MICS_KEY], "to": new, "entity": ",".join(used)[:200]}
        rec.setdefault("applied", []).append({"use": "microphones", "entities": used,
                                              "line": f"entities: {len(used)} speaker name(s) of the microphones in the entity memory's spelling"})
        return dict(reqs, **{mic_task.MICS_KEY: new})

    def _entity_record(self, reqs: Dict[str, Any], project: Optional[str], use: bool) -> Optional[Dict[str, Any]]:
        """ADR-128: the entity memory a plan applies (global + the project's store), or None when there is none. `subtitle.emphasis=entities`
        without names to highlight is refused here, before any analysis."""
        snap = entities_task.snapshot(self.workspace, project) if use else None
        rec = entities_task.plan_record(snap, reqs, self.workspace) if snap is not None else None
        if reqs.get(entities_task.EMPHASIS_KEY) == entities_task.EMPHASIS_VALUE and entities_task.EMPHASIS_KEY not in ((rec or {}).get("rewrites") or {}):
            raise ValueError(f"{entities_task.EMPHASIS_KEY}=entities highlights the names in the entity memory, and "
                             + ("this plan is made without it (--no-entities)" if not use else "it has no person, organisation, product or place "
                                f"({entities_task.store_name(None)}{' + ' + entities_task.store_name(project) if project else ''}); add them with `video-agent entities add`"))
        return rec

    def _entity_transcription(self, rec: Dict[str, Any], inputs: List[str], allowed: Optional[List[str]], params: Dict[str, Any],
                              reqs: Dict[str, Any]) -> Dict[str, Any]:
        """ADR-128: the entities as transcription-skill's domain_vocabulary and corrections, sent only to an installed contract that declares both
        and only when every engine the request can reach runs on this machine (the names never leave it). Otherwise recorded as withheld."""
        vocab, rules = entities_task.transcription_inputs(rec["entities"])
        if not vocab and not rules:
            return params
        router = self.adapter(list(allowed) if allowed else [str(Path(p).resolve().parent) for p in inputs])
        ad = router.adapter_for(TRANSCRIBE_TOOL)
        why = None
        if not isinstance(ad, TranscriptionAdapter):
            why = "transcription-skill is not installed here"
        else:
            declared = next((t.get("input") or {} for t in ad.contract.get("tools") or [] if t.get("name") == TRANSCRIBE_TOOL), {})
            engines = {str(e.get("id")): e for e in ad.contract.get("engines") or [] if isinstance(e, dict)}
            want = params.get("engine")
            reach = [engines[want]] if want in engines else list(engines.values())
            if not {"domain_vocabulary", "corrections"} <= set(declared):
                why = f"transcription-skill {ad.version} does not take domain_vocabulary / corrections (0.13.0 or later does)"
            elif not reach or any(e.get("execution_mode") != "local" or e.get("requires_network") for e in reach):
                why = ("the requested engine" if want else "an engine the Skill may pick") + " does not run locally: the names stay on this machine"
        entities_task.add_transcription(rec, vocab, rules, withheld=why)
        if why:
            return params
        return dict(params, **({"domain_vocabulary": vocab} if vocab else {}), **({"corrections": rules} if rules else {}))

    def _check_transcribe_options(self, inputs: List[str], opts: Dict[str, str], kinds: List[str], params: Dict[str, Any], allowed: Optional[List[str]],
                                  user_requirements: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """ADR-113: the transcribe.* options, checked before any analysis (agent/transcribe_options.py): the plan measures a transcript, dictionary
        segmentation's rule, the installed contract declares each option, and the Skill's own dry run of the request the analysis will send.
        Returns the provenance record. The installed contract is checked whenever transcription-skill is installed; the dry run only when the
        registry selects its tool, since without one the analysis refuses the plan itself (with the registry's reason)."""
        transcribe_task.check_plan(opts, kinds, params)
        record: Dict[str, Any] = {"rule": transcribe_task.RULE, "requested": dict(opts), "source": "--set", "checked": {"status": "not_checked"}}
        router = self.adapter(list(allowed) if allowed else [str(Path(p).resolve().parent) for p in inputs])
        ad = router.adapter_for(TRANSCRIBE_TOOL)
        if not isinstance(ad, TranscriptionAdapter):
            record["checked"]["reason"] = "transcription-skill is not installed here"
            return record
        transcribe_task.check_contract_declares(opts, ad.contract, TRANSCRIBE_TOOL)
        record.update(skill="transcription-skill", skill_version=ad.version)
        if self.tools_for(router, user_requirements).get(transcribe_task.SKILL) != TRANSCRIBE_TOOL:
            record["checked"]["reason"] = f"no tool for {transcribe_task.SKILL} here (the analysis says why)"
            return record
        Path(self.workspace).mkdir(parents=True, exist_ok=True)   # one of the allowed roots the dry run is given, as the analysis gives it
        kp = {k: v for k, v in {**params, **opts}.items() if k in ANALYSIS_KINDS["transcript"]["params"] and v is not None}
        left: List[str] = []
        deadline = _monotonic() + transcribe_task.PREFLIGHT_BUDGET_SECONDS   # one budget for every dry run of the plan, not one per input
        for p in inputs:
            remaining = min(deadline - _monotonic(), transcribe_task.PREFLIGHT_BUDGET_SECONDS)   # never above the budget (float rounding of a coarse clock)
            if remaining <= 1.0:
                left.append(f"the dry runs' {transcribe_task.PREFLIGHT_BUDGET_SECONDS:g} s budget ran out before {Path(p).name}")
                break
            r = ad.preflight({"input": p, "asset_id": "preflight", "parameters": kp}, timeout=remaining)
            if r.ok:
                record["checked"] = {"status": "accepted", "by": "the Skill's dry run", "input": Path(p).name, "parameters": kp,
                                     "cache": ((r.data or {}).get("cache") or {}).get("status")}
                return record
            err = (r.data or {}).get("error") or {}
            why = transcribe_task.preflight_refusal(err)
            if why:
                raise ValueError(f"{', '.join(transcribe_task.PREFIX + k for k in opts)}: {why}")
            left.append(f"{Path(p).name}: {err.get('code')}: {str(err.get('message') or '')[:200]}")
            if r.exit_code == 124 or err.get("code") == "TRANSCRIPTION_TIMEOUT":   # a Skill that hangs here hangs on the next input too: the analysis has its own budget
                break
        record["checked"] = {"status": "left_to_the_analysis", "by": "the Skill's dry run", "parameters": kp, "reasons": left}
        return record

    # ---- card offload (ADR-066): plan → CONFIRM → render → the verified copies become assets
    def plan_offload(self, source: str, user_requirements: Optional[Dict[str, Any]] = None, project_name: Optional[str] = None) -> ProjectIR:
        """The plan of a card offload: what ingest-skill's dry run and the card's inventory say (OBSERVED, nothing written), one TRANSFORM
        `ingest.offload` decision that is always CONFIRM, and one `media_offload` step. Without ingest-skill (or an ingest-skill this agent
        cannot use) the step has no tool and a BLOCK decision names the package; `handoffs()` then says how to install it. Requirements that
        cannot be planned (no destination, a destination that is not a mounted directory, ...) and refusals by ingest-skill's dry run
        (HASH_UNAVAILABLE, REEL_INVALID, ...) raise ValueError before anything is recorded."""
        from .agent.decision_engine import DecisionEngine
        from .models import Asset, Intent, Observation, Requirement
        reqs = dict(user_requirements or {})
        req = offload_task.parse_offload_requirements(source, reqs)
        router = self.adapter([])
        tools = self.tools_for(router)
        tool = tools.get(offload_task.SKILL)
        requirements = [Requirement(key=k, value=reqs[k], provenance="USER", source="cli") for k in sorted(reqs)]
        card = Asset(path=req.source, type="UNKNOWN", provenance="USER", status="source_card", classification={"kind": "card", "provenance": "USER"})
        observations: List[Observation] = []
        version = ""
        if tool:
            version = str(router.version_of(INGEST_OFFLOAD))
            dry = router.measure(INGEST_OFFLOAD, req.args(dry_run=True))
            if not dry.ok:
                err = dry.data.get("error") or {}
                raise ValueError(f"ingest-skill refused the offload ({err.get('code')}/{err.get('kind')}): {err.get('message') or dry.stderr_tail}")
            inv = router.measure(INGEST_INVENTORY, {"target": req.source, **({"reel": req.reel} if req.reel else {})})
            if not inv.ok:
                err = inv.data.get("error") or {}
                raise ValueError(f"ingest-skill could not inventory the card ({err.get('code')}/{err.get('kind')}): {err.get('message') or inv.stderr_tail}")
            observations.append(Observation(kind=offload_task.PLAN_OBS_KIND, asset_id=card.id, source=f"{INGEST_OFFLOAD}@{version}", data=offload_task.plan_summary(dry.data["summary"]),
                                            skill="ingest", skill_version=version, tool=INGEST_OFFLOAD, parameters=req.args(dry_run=True)))
            observations.append(Observation(kind=offload_task.CARD_OBS_KIND, asset_id=card.id, source=f"{INGEST_INVENTORY}@{version}", data=offload_task.card_summary(inv.data["inventory"]),
                                            skill="ingest", skill_version=version, tool=INGEST_INVENTORY, parameters={"target": req.source}))
            roots = observations[0].data["roots"]
        else:
            name = req.reel if (req.name_by == "reel" and req.reel) else Path(req.source).name   # without ingest-skill a reel from the card cannot be read
            roots = [str(Path(d) / req.project / name) if req.project else str(Path(d) / name) for d in req.destinations]
        intent = Intent(primary="ingest", provenance="USER", reason="a card folder with explicit destinations (ingest.dest)")
        eng = DecisionEngine(resolve_rules([]), intent, DecisionEngine.evidence_index(observations=observations, requirements=requirements), requirements)
        params = {k: v for k, v in {"source": req.source, "destinations": req.destinations, "project": req.project, "hash": req.hash, "name_by": req.name_by,
                                     "reel": req.reel, "roots": roots}.items() if v is not None}
        plan_obs = observations[0].data if observations else {}
        what = (f"{plan_obs.get('files')} file(s), {plan_obs.get('bytes_total')} bytes, reel {((plan_obs.get('card') or {}).get('reel') or {}).get('id')}" if observations
                else "size unknown (ingest-skill is not available to read the card)")
        dec = eng.decide(subject=offload_task.SUBJECT, type="TRANSFORM", decision=f"offload {req.source} to {len(req.destinations)} destination(s): " + ", ".join(roots),
                         reason=f"the user named the destination(s) ({offload_task.KEY_DEST}); {what}; every copy is read back ({req.hash}), nothing is overwritten"
                                + ("; " + "; ".join(req.warnings) if req.warnings else ""),
                         evidence=[r.id for r in requirements] + [o.id for o in observations], risk="MEDIUM",
                         approval={"approval": "CONFIRM", "setting": None, "notes": ["fixed CONFIRM: an offload writes the user's drives; never AUTO, no policy key lowers it (ADR-066)"]},
                         confidence=1.0, provenance="USER", params=params, requirements=requirements, serves_intent="ingest")
        if not tool:
            spec = self.registry.get(offload_task.SKILL)
            _, why = self.registry.select_tool(spec.name, self.caps.resolve(), router.supports)
            eng.decide(subject=offload_task.SUBJECT, type="BLOCK", decision="BLOCK: the offload is handed off to ingest-skill",
                       reason=f"no tool for {spec.name} here ({why}); install ingest-skill and plan again, or offload the card with it directly (see the plan's handoff)",
                       evidence=[f"skill:{spec.name}"], risk="HIGH", approval="BLOCK", confidence=1.0, provenance="SYSTEM", params={"skill": spec.name, "missing": ["ingest"]})
        ir = ProjectIR.new(project_name or Path(req.source).name, {"name": "offload", "version": "1", "chain": []}, self.workspace)
        d = ir.doc
        d["project"]["kind"] = offload_task.PROJECT_KIND
        d["request"] = Request(raw="", args={"inputs": [req.source], "profile": "offload", "requirements": reqs}).to_dict()
        d["requirements"] = [r.to_dict() for r in requirements]
        d["source"] = {"agent_version": __version__, "tool_versions": self.tool_versions(), "generator": "video-agent plan (offload)"}
        d["assets"] = {card.id: card.to_dict()}
        d["analysis"]["observations"] = [o.to_dict() for o in observations]
        d["analysis"]["warnings"] = list(req.warnings) + list((observations[1].data.get("warnings") if len(observations) > 1 else []) or [])
        d["intent"] = intent.to_dict()
        d["decisions"] = [x.to_dict() for x in eng.decisions]
        d["plan"] = {"id": new_id("plan"), "project_id": d["project"]["id"], "version": 1, "objective": "verified offload of a card to the destinations the user named",
                     "steps": [{"id": offload_task.STEP_ID, "order": 1, "skill": offload_task.SKILL, "tool": tool, "inputs": [card.id], "params": params, "outputs": [],
                                "depends_on": [], "evidence": [o.id for o in observations], "decision_ids": [dec.id], "decision_id": dec.id, "temporal_scope": None}],
                     "summary": [f"offload {req.source} → {', '.join(roots)} ({req.hash} read-back, ingest-manifest.json + ASC MHL per destination)"] + list(req.warnings)}
        d["qa"]["required"] = []
        d["execution"]["allowed_inputs"] = [req.source]
        d["execution"]["recovery_policy"]["max_attempts"] = 1   # a copy to the user's drives is never re-run automatically
        d["provenance"].update({"source_hashes": {}, "profile_version": "1", "skill_versions": {offload_task.SKILL: self.registry.get(offload_task.SKILL).version},
                                "tool_versions": d["source"]["tool_versions"]})
        ir.refresh_plan_status()
        ir.finalize_hash()
        return ir

    def plan_blank(self, request_text: str = "", user_requirements: Optional[Dict[str, Any]] = None, copy: Optional[str] = None, music: Optional[str] = None,
                   brief: str = "", brief_answer: Any = None, ai_model: str = "host-chat", project_name: Optional[str] = None) -> ProjectIR:
        """ADR-151 / ADR-152 (roadmap step 18): the plan of a production with no source media -- a text-only PV, an opening, a loop. The brief (`brief`, else
        the request text) is read into the motion slots (ADR-150: duration, style, bpm, aspect, loop, alpha), `copy` is the text on screen and `music` an
        optional bed; every slot is checked against the contract of the renderer that will make the clip (hyperframes-skill, or remotion-ffmpeg-skill when
        `remotion.comp` / `remotion.project` are given). What the brief leaves open (no duration, no style, no copy, an unknown style, a kit or font named
        without its file) raises `NeedsAnswers` with the questions: nothing is guessed and nothing is written. The plan is one TRANSFORM `video.blank_scene`
        (always CONFIRM: a render of new graphics) and one step; without a runnable renderer a BLOCK decision names what is missing."""
        from .agent.decision_engine import DecisionEngine
        from .models import Asset, Intent, Observation, Requirement
        explicit = dict(user_requirements or {})
        _check_requirement_keys(explicit, blank=True)
        self._ai_calls = []
        text = (brief or "").strip() or (request_text or "").strip()
        rec = self.extract_brief(text, explicit, "generic", answer=brief_answer, ai_model=ai_model, blank=True) if text else None
        values = {**brief_task.values_of(rec), **explicit}
        open_q = [q for q in ((rec or {}).get("questions") or []) if q["slot"] not in values]
        try:
            spec = blank_task.parse_blank(values, copy, music)
        except blank_task.NeedsAnswers as e:
            seen = {q["slot"] for q in e.questions}
            raise blank_task.NeedsAnswers(e.questions + [q for q in open_q if q["slot"] not in seen])
        if open_q:
            raise blank_task.NeedsAnswers(open_q)
        engine = spec["engine"]
        skill_name = blank_task.HYPERFRAMES_SKILL if engine == "hyperframes" else blank_task.REMOTION_SKILL
        package = "hyperframes-skill" if engine == "hyperframes" else "remotion-ffmpeg-skill"
        roots = sorted({str(Path(x).resolve().parent) for x in (copy, spec.get("music"), spec.get("kit"), spec.get("font"), spec.get("font_file")) if x}
                       | ({spec["project"]} if spec.get("project") else set()))
        router = self.adapter(roots)
        tools = self.tools_for(router, values)
        tool = tools.get(skill_name)
        blocked_why = ""
        if tool:
            a = router.adapter_for(tool)
            if engine == "hyperframes" and hasattr(a, "blank_problems") and a.blank_problems():
                tool, blocked_why = None, "; ".join(a.blank_problems())
        else:
            blocked_why = self.registry.select_tool(skill_name, self.caps.resolve(), router.supports)[1]
        observations: List[Observation] = []
        assets: Dict[str, Any] = {}
        if spec.get("music"):
            m = Asset(path=spec["music"], type="MUSIC", provenance="USER", status="source_music")
            assets[m.id] = m
            mp = tools.get("media_probe")
            if mp:
                pr = router.measure(mp, {"inputs": [spec["music"]]})
                facts = (pr.data.get("observation", {}).get("data", pr.data) if pr.ok and isinstance(pr.data, dict) else {}) or {}
                dur = facts.get("duration")
                if isinstance(dur, (int, float)):
                    observations.append(Observation(kind="media_probe", asset_id=m.id, source=f"{mp}@{router.version_of(mp)}", data={k: facts.get(k) for k in ("duration", "audio", "format") if k in facts},
                                                    skill="media_probe", skill_version=str(router.version_of(mp)), tool=mp, parameters={"inputs": [spec["music"]]}))
                    if float(dur) + 0.05 < spec["duration"]:
                        raise EditRequirementError(f"the music is {float(dur):.2f} s, the clip {spec['duration']:g} s: the music must be at least as long as the clip (trim or extend it first)")
                    spec["music_seconds"] = round(float(dur), 3)
            else:
                spec["warnings"].append("the music's length was not measured (no probe tool here): the render checks that its audio is as long as the clip")
        requirements: List[Requirement] = (brief_task.requirements_of(rec, explicit.keys()) if rec else []) + [Requirement(key=k, value=explicit[k], provenance="USER", source="cli") for k in sorted(explicit)]
        for k, v in ((blank_task.COPY_KEY, copy), (blank_task.MUSIC_KEY, music)):
            if v:
                requirements.append(Requirement(key=k, value=os.path.basename(v), provenance="USER", source=f"cli:--{k}"))
        intent = Intent(primary="blank_production", provenance="USER", reason="no input media: a clip made from the copy and the brief's motion slots")
        eng = DecisionEngine(resolve_rules([]), intent, DecisionEngine.evidence_index(observations=observations, requirements=requirements), requirements)
        params = blank_task.step_params(spec)
        dec = eng.decide(subject=blank_task.SUBJECT, type="TRANSFORM", decision=f"make {blank_task.describe(spec)}",
                         reason=f"the user asked for a production with no source media; every number is the user's or {package}'s contract: the file is rendered and verified by the Skill, then probed by the "
                                f"agent against {spec['width']}x{spec['height']}, {spec['duration']:g} s, {spec['codec']}" + (", alpha" if spec["alpha"] else "") + (", audio" if spec.get("music") else "")
                                + ("; defaults used: " + "; ".join(spec["defaults"]) if spec["defaults"] else ""),
                         evidence=[r.id for r in requirements] + [o.id for o in observations], risk="MEDIUM",
                         approval={"approval": "CONFIRM", "setting": None, "notes": ["fixed CONFIRM: a browser or Remotion render of new graphics, not a cut of the user's footage (ADR-151); no policy key lowers it"]},
                         confidence=1.0, provenance="USER", params=params, requirements=requirements, serves_intent="blank_production")
        if tool is None:
            eng.decide(subject=blank_task.SUBJECT, type="BLOCK", decision="BLOCK: the clip cannot be made here",
                       reason=f"{skill_name}: {blocked_why or 'not available'} (never made another way, never replaced by a file the agent picks)", confidence=1.0,
                       evidence=[r.id for r in requirements[:1]], risk="HIGH", approval="BLOCK", provenance="SYSTEM", params={"skill": skill_name, "missing": [package]}, requirements=requirements)
        ir = ProjectIR.new(project_name or ("blank-" + str(spec.get("style") or spec.get("comp") or "scene")), {"name": "blank", "version": "1", "chain": []}, self.workspace)
        d = ir.doc
        d["project"]["kind"] = blank_task.PROJECT_KIND
        d["request"] = Request(raw=request_text or "", args={"inputs": [], "profile": "blank", "requirements": explicit, "copy": copy, "music": music,
                                                              **({"brief": rec} if rec else {})}).to_dict()
        d["requirements"] = [r.to_dict() for r in requirements]
        d["source"] = {"agent_version": __version__, "tool_versions": self.tool_versions(), "generator": "video-agent plan (blank)"}
        d["assets"] = {k: v.to_dict() for k, v in assets.items()}
        d["analysis"]["observations"] = [o.to_dict() for o in observations]
        d["analysis"]["warnings"] = list(spec["warnings"])
        d["intent"] = intent.to_dict()
        d["decisions"] = [x.to_dict() for x in eng.decisions]
        d["plan"] = {"id": new_id("plan"), "project_id": d["project"]["id"], "version": 1, "objective": "a clip made from the copy and the brief's motion slots, with no source media",
                     "steps": [{"id": blank_task.STEP_ID, "order": 1, "skill": skill_name, "tool": tool, "inputs": list(assets), "params": params, "outputs": [blank_task.OUT_ID],
                                "depends_on": [], "evidence": [o.id for o in observations], "decision_ids": [dec.id], "decision_id": dec.id, "temporal_scope": None}],
                     "summary": [f"no source media: {blank_task.describe(spec)}"] + list(spec["defaults"]) + list(spec["warnings"])}
        d["qa"]["required"] = []
        d["execution"]["allowed_inputs"] = roots
        d["execution"]["recovery_policy"]["max_attempts"] = 1   # a render of new graphics is not re-run on a guess: the Skill's own failure is reported
        d["execution"]["blank"] = spec
        d["provenance"].update({"source_hashes": {}, "profile_version": "1", "skill_versions": {skill_name: self.registry.get(skill_name).version}, "tool_versions": d["source"]["tool_versions"]})
        ir.refresh_plan_status()
        ir.finalize_hash()
        return ir

    def _blank_probe(self, router: ToolRouter, path: str) -> Dict[str, Any]:
        """The file the step made, read back by the agent's own media engine (ffmpeg-skill probe): the facts the plan is compared with."""
        tools = self.tools_for(router)
        if "media_probe" not in tools:
            raise ValueError("no probe tool here (ffmpeg-skill): the clip cannot be verified")
        pr = router.measure(tools["media_probe"], {"inputs": [path]})
        if not pr.ok or not isinstance(pr.data, dict):
            raise ValueError(f"the probe of the clip failed: {pr.stderr_tail}")
        return (pr.data.get("observation", {}).get("data", pr.data) if isinstance(pr.data.get("observation"), dict) else pr.data) or {}

    def _execute_blank(self, ir: ProjectIR, ir_path: str, job: Job, store: JobStore, approved: List[str], who: str, timeout: Optional[float]) -> Dict[str, Any]:
        """The approved clip with no source media: the step's Skill makes it (verified by the Skill itself), then the agent probes the file against the plan
        (size, length, codec, alpha, audio) and registers it as an artifact (stage `candidate` when the probe agrees, `working` when it does not)."""
        from .models import Operation
        from .tools.skill_process import sha256_file
        step = next(st for st in ir.doc["plan"]["steps"] if st["id"] == blank_task.STEP_ID)
        spec = ir.doc["execution"]["blank"]
        job.transition("EXECUTING")
        store.save(job)
        router = self.adapter(ir.doc["execution"].get("allowed_inputs") or [])
        ext = {"h264": ".mp4", "vp9": ".webm", "prores": ".mov"}[spec["codec"]]
        out_path = str(job.dir / "ops" / "blank" / (f"blank_scene{ext}" if spec["engine"] == "hyperframes" else "blank_scene.mp4"))
        op = Operation(tool=step["tool"], args=blank_task.op_args(spec), inputs=list(step.get("inputs") or []), outputs=[blank_task.OUT_ID], decision_ids=list(step["decision_ids"]),
                       kind="transform", id=blank_task.OP_ID, skill=step["skill"])
        ex = Executor(router, max_attempts=1, timeout=timeout)
        result = ex.run([op], {blank_task.OUT_ID: out_path})
        r = result.results[-1] if result.results else None
        data = (r.data if r is not None else {}) or {}
        rec: Dict[str, Any] = {"job_id": job.id, "at": now_iso(), "tool": op.tool, "version": str(router.version_of(op.tool)), "engine": spec["engine"]}
        out: Dict[str, Any] = {"job": None, "status": result.status, "execution": result.to_dict(), "approved": approved, "blank": rec}
        artifacts: List[Any] = []
        if result.status == "COMPLETED":
            made = str(data.get("output") or (r.output if r is not None else "") or out_path)
            job.transition("QA", "probing the clip against the plan")
            try:
                facts = self._blank_probe(router, made)
                why = blank_task.verify_probe(spec, facts)
            except (ValueError, ToolError) as e:
                facts, why = {}, [str(e)]
            v = facts.get("video") or {}
            items = [{"layer": "video", "name": "probe_matches_plan", "kind": "measurement", "status": "PASS" if not why else "FAIL",
                      "observed": {"width": v.get("width"), "height": v.get("height"), "duration": facts.get("duration"), "codec": v.get("codec"), "pix_fmt": v.get("pix_fmt"),
                                   "audio": bool(facts.get("audio"))},
                      "expected": spec["expected"], "detail": "; ".join(why)}]
            rec.update(status="COMPLETED" if not why else "REVIEW", output=made, sha256=sha256_file(made),
                       probe={"matches_plan": not why, "problems": why, "facts": {k: facts.get(k) for k in ("duration", "format", "size_bytes")},
                              "video": {k: v.get(k) for k in ("codec", "width", "height", "fps", "pix_fmt", "nb_frames")}},
                       skill_result={k: data.get(k) for k in ("codec", "expected", "alpha", "hyperframes", "ffmpeg_skill", "segments", "loop_seam", "beat_lock", "beat_moves", "cards", "lint",
                                                              "comp", "look", "warnings", "steps")})
            try:
                st = self.artifact_store()
                chk = st.integrity(made)
                if not chk["ok"]:
                    raise ArtifactError(chk["error"].split(":")[0], f"{made}: {chk['error']}")
                art_qa = "PASS" if not why else "FAIL"
                a = Artifact(path=made, type="MASTER", hash=chk["sha256"], source=list(step.get("inputs") or []), generation=1, tool=op.tool, tool_version=rec["version"],
                             capability_id=step["skill"], provider_id=op.tool.split("/", 1)[0], qa_status=art_qa, stage="candidate" if not why else "working",
                             id=artifact_id(ir.doc["project"]["id"], ir.doc["plan"].get("id", ""), blank_task.OUT_ID, chk["sha256"]), logical_name=blank_task.OUT_ID,
                             project_id=ir.doc["project"]["id"], plan_id=ir.doc["plan"].get("id", ""), plan_version=ir.version, job_id=job.id, jobs=[job.id], format=spec["codec"],
                             size=chk["size"], media={"measured_by": "media_probe", "width": v.get("width"), "height": v.get("height"), "duration": facts.get("duration"), "codec": v.get("codec")},
                             operations=[op.id], step_id=step["id"], decision_ids=list(step["decision_ids"]),
                             qa={"status": art_qa, "pass": 0 if why else 1, "warn": 0, "fail": 1 if why else 0, "items": items},
                             provenance={"ir_path": ir_path, "plan_hash": ir.plan_hash(), "ir_hash": ir.doc["provenance"].get("ir_hash"), "provenance_path": str(job.dir / "provenance.json")})
                artifacts = [st.register(a)]
            except ArtifactError as e:
                rec.update(status="FAILED", error={"kind": e.kind, "message": str(e)})
                job.transition("FAILED", f"artifact registration failed: {e}")
                out["status"] = "FAILED"
            else:
                out["qa"] = {"status": "PASS" if not why else "FAIL", "items": items}
                job.artifacts = [x.to_dict() for x in artifacts]
                out["artifacts"] = job.artifacts
                job.transition("COMPLETED" if not why else "REVIEW", "clip probed: " + ("matches the plan" if not why else "; ".join(why)[:300]))
                if why:
                    out["status"] = "REVIEW"
        else:
            err = data.get("error") or {}
            rec.update(status=result.status, error={k: err.get(k) for k in ("code", "message", "retryable", "recovery_class", "exit_code")})
            if result.recovery:
                last = result.recovery[-1]
                out["error"] = {k: last.get(k) for k in ("error_class", "code", "recovery_class", "retry_helps", "fix", "tool", "op", "reason")}
            job.transition(result.status if result.status in ("FAILED", "BLOCKED", "CANCELLED") else "FAILED", f"{err.get('code')}: {str(err.get('message') or '')[:300]}")
        ir.doc["execution"]["blank_result"] = rec
        ir.doc["provenance"]["runs"].append({"job_id": job.id, "at": now_iso(), "status": out["status"], "who": who, "plan_hash": job.plan_hash, "plan_version": ir.version,
                                             "resumed_from": None, "skipped": [], "preflight": dict(ir.doc["execution"].get("preflight") or {})})
        save_ir(ir, ir_path)
        save_ir(ir, str(job.dir / "ir.json"))
        write_audit(str(job.dir / "provenance.json"), {"kind": "blank", "who": who, "at": now_iso(), "plan_hash": job.plan_hash, "plan_version": ir.version, "decisions": step["decision_ids"],
                                                       "reviews": ir.doc["execution"].get("reviews", {}), "blank": rec, "results": [x.to_dict() for x in result.results]})
        (job.dir / "report.json").write_text(json.dumps({k: v for k, v in out.items() if k != "job"}, indent=2, default=str, ensure_ascii=False) + "\n", encoding="utf-8")
        store.save(job)
        out["job"] = job.to_dict()
        out["report"] = str(job.dir / "report.json")
        return out

    def _execute_offload(self, ir: ProjectIR, ir_path: str, job: Job, store: JobStore, approved: List[str], who: str, timeout: Optional[float]) -> Dict[str, Any]:
        """The approved copy (ingest offload), then the admission of the copies and their inventory as new assets (ADR-066). Never re-run
        automatically; a completed offload is not copied again by a second render (BLOCKED with the earlier job; re-plan the card for that)."""
        from .agent.offload import OP_ID, STEP_ID
        from .models import Operation
        prev = (ir.doc["execution"].get("offload") or {})
        if prev.get("status") == "COMPLETED":
            job.transition("BLOCKED", f"offload already completed in job {prev.get('job_id')}")
            store.save(job)
            return {"job": job.to_dict(), "status": "BLOCKED", "blocked": [], "approved": approved, "offload": prev,
                    "hint": f"this card was offloaded by job {prev.get('job_id')}; plan the card again to copy it once more (ingest-skill skips identical files)"}
        step = next(st for st in ir.doc["plan"]["steps"] if st["id"] == STEP_ID)
        p = step["params"]
        args = {"source": p["source"], "destinations": list(p["destinations"]), "hash": p.get("hash", "sha256"), "name_by": p.get("name_by", "folder"), "dry_run": False}
        args.update({k: p[k] for k in ("project", "reel") if p.get(k)})
        job.transition("EXECUTING")
        store.save(job)
        router = self.adapter([])
        op = Operation(tool=step["tool"], args=args, inputs=[], outputs=[], decision_ids=list(step["decision_ids"]), kind="transform", id=OP_ID)
        ex = Executor(router, max_attempts=1, timeout=timeout)
        result = ex.run([op], {})
        r = result.results[-1] if result.results else None
        data = (r.data if r is not None else {}) or {}
        if data.get("report") is not None:
            (job.dir / "offload-report.json").write_text(json.dumps(data["report"], indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        summary = data.get("summary") or {}
        rec: Dict[str, Any] = {"job_id": job.id, "at": now_iso(), "tool": op.tool, "ingest_version": str(router.version_of(op.tool)), "summary": summary,
                               "report": str(job.dir / "offload-report.json") if data.get("report") is not None else None}
        out: Dict[str, Any] = {"job": None, "status": result.status, "execution": result.to_dict(), "approved": approved, "offload": rec}
        if result.status == "COMPLETED":
            job.transition("QA", "admitting the verified copies")
            try:
                lifted = self._lift_offload(ir, router, data, args, job.id, rec)
            except (ValueError, ToolError) as e:
                rec.update({"status": "FAILED", "error": {"kind": "INVALID_OUTPUT", "message": str(e)}})
                job.transition("FAILED", f"offload copies not admitted: {e}")
                out["status"] = "FAILED"
            else:
                rec.update({"status": "COMPLETED", **lifted})
                job.transition("COMPLETED", f"offloaded to {len(summary.get('destinations') or [])} destination(s); {len(lifted['asset_ids'])} asset(s)")
        else:
            err = (data.get("error") or {})
            rec.update({"status": result.status, "error": {k: err.get(k) for k in ("code", "kind", "message", "retryable", "recovery_class", "exit_code", "details")}})
            # ingest-skill's own re-check of each destination that holds a manifest (reads only): its failure codes per file, for the person who fixes the drive
            checks = []
            for dd in ((err.get("details") or {}).get("destinations") or []):
                if not dd.get("ok") and dd.get("manifest") and Path(str(dd["manifest"])).is_file():
                    v = router.measure(INGEST_VERIFY, {"target": dd["root"]})
                    checks.append({"root": dd["root"], "verified": bool(v.data.get("verified")) if v.ok else None, "failures": v.data.get("failures") if v.ok else [],
                                   "error": None if v.ok else (v.data.get("error") or {}).get("message")})
            rec["verify"] = checks
            out["hint"] = ("fix what the error names (a full or unplugged drive, a conflicting file), then render again: ingest-skill resumes the copy "
                           "(identical files are skipped, nothing is overwritten); destinations already complete stay as they are")
            job.transition(result.status if result.status in ("FAILED", "BLOCKED", "CANCELLED") else "FAILED", f"offload {err.get('code')}/{err.get('kind')}: {str(err.get('message') or '')[:300]}")
        ir.doc["execution"]["offload"] = rec
        ir.doc["provenance"]["runs"].append({"job_id": job.id, "at": now_iso(), "status": out["status"], "who": who, "plan_hash": job.plan_hash, "plan_version": ir.version,
                                             "resumed_from": None, "skipped": [], "preflight": dict(ir.doc["execution"].get("preflight") or {})})
        save_ir(ir, ir_path)
        save_ir(ir, str(job.dir / "ir.json"))
        write_audit(str(job.dir / "provenance.json"), {"kind": "offload", "who": who, "at": now_iso(), "plan_hash": job.plan_hash, "plan_version": ir.version,
                                                       "decisions": step["decision_ids"], "reviews": ir.doc["execution"].get("reviews", {}), "offload": rec,
                                                       "results": [x.to_dict() for x in result.results]})
        (job.dir / "report.json").write_text(json.dumps({k: v for k, v in out.items() if k != "job"}, indent=2, default=str) + "\n", encoding="utf-8")
        store.save(job)
        out["job"] = job.to_dict()
        out["report"] = str(job.dir / "report.json")
        return out

    def _lift_offload(self, ir: ProjectIR, router: ToolRouter, data: Dict[str, Any], args: Dict[str, Any], job_id: str, rec: Dict[str, Any]) -> Dict[str, Any]:
        """Admission of a completed offload and the new assets: every destination's ingest-manifest.json lists every file of the report with
        the report's hash and size; the inventory of the first destination's copy (ingest inventory, reads only) names its recordings; each
        member file is under that copy, present, of its manifest size, and -- with sha256 -- of its manifest hash when the agent's own analysis
        hashed it. The agent's analysis of the copies runs when the media engine can read them; otherwise the assets carry ingest-skill's facts."""
        from .models import Asset
        report, summary = data["report"], data["summary"]
        algo = str(report.get("hash"))
        files = {f["path"]: f for f in report.get("files") or [] if isinstance(f, dict)}
        dests = summary.get("destinations") or []
        for dd in dests:
            man = json.loads(Path(str(dd["manifest"])).read_text(encoding="utf-8"))
            entries = {e.get("path"): e for e in man.get("files") or [] if isinstance(e, dict)}
            for path, f in files.items():
                e = entries.get(path)
                if e is None or e.get(algo) != (f.get("hashes") or {}).get(algo) or e.get("size") != f.get("size"):
                    raise ValueError(f"{dd['manifest']} does not list {path} with the reported {algo} and size")
        primary = Path(str(dests[0]["root"]))
        inv_res = router.measure(INGEST_INVENTORY, {"target": str(primary)})
        if not inv_res.ok:
            err = inv_res.data.get("error") or {}
            raise ValueError(f"ingest inventory of {primary} failed ({err.get('code')}/{err.get('kind')}): {err.get('message')}")
        inv = inv_res.data["inventory"]
        rels: List[str] = []
        for c in inv.get("clips") or []:
            for m in c.get("members") or []:
                rel = str(m.get("path"))
                f = (primary / rel).resolve()
                if ".." in Path(rel).parts or not str(f).startswith(str(primary.resolve())) or not f.is_file():
                    raise ValueError(f"inventory names {rel!r}, which is not a file of the copy {primary}")
                if rel not in files or f.stat().st_size != files[rel].get("size"):
                    raise ValueError(f"{rel}: not in the offload report, or its size differs from the copied file")
                rels.append(rel)
        paths = [str((primary / rel).resolve()) for rel in rels]
        warnings: List[str] = []
        assets: List[Any] = []
        observations: List[Any] = []
        if paths:
            try:
                _, _, analysis = self.analyze(paths, "generic", allowed_inputs=[str(primary)], hash_sources=True)
                assets, observations = list(analysis.assets), list(analysis.observations)
                warnings += list(analysis.warnings or [])
            except Exception as e:  # noqa: BLE001 -- the copies are verified whether or not the media engine can read them (e.g. BRAW, no engine)
                warnings.append(f"the agent's analysis of the copies did not run ({str(e)[:300]}); the assets carry ingest-skill's facts only")
                facts = {str((primary / str(m.get('path'))).resolve()): (c, m) for c in inv.get("clips") or [] for m in c.get("members") or []}
                for pth in paths:
                    c, m = facts[pth]
                    h = (m.get("hash") or {}) if isinstance(m.get("hash"), dict) else {}
                    assets.append(Asset(path=pth, type="UNKNOWN", hash=h.get("value") if h.get("algorithm") == "sha256" else None,
                                        technical={"duration": m.get("duration_s"), "size": m.get("size")}, provenance="OBSERVED", status="ingested"))
        by_path = {str(Path(a.path).resolve()): a for a in assets}
        asset_of = {rel: by_path[str((primary / rel).resolve())].id for rel in rels}
        if algo == "sha256":
            for rel in rels:
                a = by_path[str((primary / rel).resolve())]
                want = (files[rel].get("hashes") or {}).get("sha256")
                if a.hash and a.hash != want:
                    raise ValueError(f"{rel}: the agent's sha256 {a.hash} != ingest-skill's {want} (the copy changed after it was verified)")
        for c in inv.get("clips") or []:   # a recording split across files: its members point at one another, in order
            ids = [asset_of[str(m.get("path"))] for m in c.get("members") or []]
            for i, aid in enumerate(ids):
                a = next(x for x in assets if x.id == aid)
                a.status = "ingested"
                a.relationships = list(a.relationships or []) + [{"kind": "spanned_member", "target": t, "metadata": {"clip_id": c.get("clip_id"), "index": j}}
                                                                 for j, t in enumerate(ids) if t != aid]
        version = str(rec.get("ingest_version") or "")
        clip_obs = offload_task.clip_observations(inv, report, summary, asset_of, version, {"job_id": job_id, "offload_report": rec.get("report"),
                                                                                            "started_at": report.get("started_at"), "finished_at": report.get("finished_at")})
        ir.doc["assets"].update({a.id: a.to_dict() for a in assets})
        ir.doc["analysis"]["observations"] += [o.to_dict() for o in observations] + [o.to_dict() for o in clip_obs]
        ir.doc["analysis"]["warnings"] = list(ir.doc["analysis"].get("warnings") or []) + warnings + [f"inventory: {w}" for w in inv.get("warnings") or []]
        ir.doc["provenance"]["source_hashes"].update({a.id: a.hash for a in assets})
        return {"asset_ids": [asset_of[rel] for rel in rels], "paths": paths, "clip_count": inv.get("clip_count"), "spanned_count": inv.get("spanned_count"),
                "reel": (inv.get("card") or {}).get("reel"), "observations": [o.id for o in clip_obs], "warnings": warnings,
                "next": "video-agent plan " + " ".join(paths[:3]) + (" ..." if len(paths) > 3 else "")}

    def extract_brief(self, text: str, explicit: Optional[Dict[str, Any]] = None, profile_name: str = "generic",
                      answer: Any = None, ai_model: str = "host-chat", blank: bool = False) -> Dict[str, Any]:
        """ADR-061 `requirements_extraction`: brief → validated `--set` keys. Who reads it: the chat model's `answer` (host
        provider) if given, else the configured AI provider if available, else the rule-based reader (agent/brief.parse_brief);
        an AI failure or a host that has not answered yet falls back to the rules with the reason recorded. Whoever read it,
        every key is validated like `--set` (unknown keys / invalid values refused with the reason) and explicit keys win.
        Returns the record stored in the request (`request.args.brief`) and printed by `plan --brief` / `brief`.
        blank (ADR-150): the brief of a production with no source media -- the allowed keys are the motion slots (motion.style / .duration / .bpm,
        aspect, loop, alpha), checked against the renderers' contracts; what the brief leaves open or names wrongly (an unknown style, several lengths,
        a kit or a font that needs a file) comes back in `questions`, never as a guess."""
        from .providers.host import HOST_BRIEF_RULES, HostProvider, load_brief_answer
        explicit = dict(explicit or {})
        text = (text or "").strip()[:brief_task.MAX_BRIEF_CHARS]
        if answer is not None:
            answered, answered_unmapped = load_brief_answer(answer)
            provider: AIProvider = HostProvider(requirements=answered, unmapped=answered_unmapped, model=ai_model)
        else:
            provider = self.provider
        allowed = motion_brief_task.BRIEF_SLOT_KEYS if blank else BRIEF_REQUIREMENT_KEYS
        check = (lambda reqs: _check_requirement_keys(reqs, blank=True)) if blank else _check_requirement_keys
        request = brief_task.build_request(text, allowed, explicit)
        record: Dict[str, Any] = {"text": text, "method": "rules", "provider": None, "model": None, "fallback": None, "warnings": []}
        candidates: Optional[List[Dict[str, Any]]] = None
        unmapped: List[Dict[str, Any]] = []
        if isinstance(provider, HostProvider) and provider.requirements is None:
            record["fallback"] = "the chat model has not answered the brief yet (host provider): rule-based reading until it does"
            record["host_request"] = {"task_type": request.task_type, "rules": HOST_BRIEF_RULES, "result_shape": request.schema, "inputs": request.inputs,
                                      "context": request.context, "next": "answer as JSON, then plan again with --brief-requirements <file> (MCP: brief_requirements)"}
        elif provider.available():
            profile = load_profile(profile_name)
            rules = resolve_rules(SYSTEM_CONSTRAINTS + profile.rules + _request_rules(explicit))
            reasoner = AIReasoner(provider, max_calls=int(rules.get("analysis.budget.max_ai_calls", DEFAULT_MAX_AI_CALLS)), calls=self._ai_calls)
            try:
                resp = reasoner.ask(request)
                candidates, unmapped, record["warnings"] = brief_task.candidates_from_response(resp, text)
                record.update(method="ai", provider=resp.provider, model=resp.model)
            except AIProviderError as e:
                record["fallback"] = f"AI provider {provider.name} failed ({e.kind}): rule-based reading"
        else:
            record["fallback"] = "no AI provider configured: rule-based reading"
        questions: List[Dict[str, Any]] = []
        if candidates is None:
            if blank:
                candidates, unmapped, questions = brief_task.parse_brief_blank(text)
            else:
                candidates, unmapped = brief_task.parse_brief(text)
        source = f"{brief_task.SOURCE_AI}:{record['provider']}/{record['model']}" if record["method"] == "ai" else brief_task.SOURCE_RULES
        provenance = "AI_GENERATED" if record["method"] == "ai" else "USER"
        accepted, refused, overridden = brief_task.validate_candidates(candidates, allowed, explicit, check)
        record.update(accepted=[{**c, "provenance": provenance, "source": source} for c in accepted.values()], refused=refused, overridden=overridden, unmapped=unmapped)
        if blank:
            record["blank"] = True
            record["questions"] = questions + motion_brief_task.questions_of_refused(refused)
        return record

    def _reason(self, request: Request, profile, rules, analysis: AnalysisResult, suppressed: Optional[List[Dict[str, Any]]] = None, prior_ai=None,
                project_id: str = "", plan_version: int = 1):
        """Requirements → Intent → Inference → Decision → Plan. `suppressed` lists (subject, asset_id) pairs the user rejected:
        the planner must not propose them again. Returns (reqs, intent, inferences, decisions, plan, dropped)."""
        caps = self.caps.resolve()
        router = self.adapter([])
        explicit, default = self._providers((request.args or {}).get("requirements"))
        tools = self.registry.resolve_tools(caps, router.supports, explicit=explicit, default=default)
        reqs = extract_requirements(request, profile, rules)
        rm = requirement_map(reqs)
        intent = resolve_intent(reqs)
        target = rm.get("audio.loudness.target_lufs")
        inferences = infer(analysis, rules, target_lufs=float(target.value) if target else None, tolerance_lu=float(rules.get("audio.loudness.tolerance_lu", 2.0)))
        # situation understanding (ADR-026): events → ProductionContexts (derived, reference-centred) → generic deterministic inferences
        contexts = build_contexts(analysis.timeline.events, analysis.assets, analysis.observations, inferences)
        inferences += infer_from_contexts(contexts, {e.id: e for e in analysis.timeline.events}, {a.id: (a.technical or {}).get("duration") for a in analysis.assets})
        view = edit_view_task.view_for(analysis, rm)   # ADR-143: None unless `edit_view` is on; a view that cannot be made refuses the plan with the reason
        inferences += self._ai_inferences(analysis, rules, prior_ai, request_text=request.raw, intent=intent.primary, edit_view=view,
                                          extra_intents=([TAKE_AI_INTENT] if parse_takes_requirements(rm) is not None else [])
                                          + ([word_cut_task.AI_INTENT] if word_cut_task.parse_word_cut_requirements(rm) is not None else [])
                                          + ([semantic_task.AI_INTENT] if semantic_task.parse_semantic_requirements(rm) is not None else [])
                                          + ([chapters_task.AI_INTENT] if chapters_task.parse_chapter_requirements(rm) is not None else [])
                                          + ([shorts_task.AI_INTENT] if shorts_task.parse_shorts_requirements(rm) is not None else []),
                                          # ADR-109: the numbered words the AI names ranges of (indices and text, never times to write back)
                                          # ADR-137: the numbered segments the AI names chapter starts by
                                          extra_context={**(word_cut_task.ai_context(analysis, view) if word_cut_task.parse_word_cut_requirements(rm) is not None else {}),
                                                         # ADR-142: the sentences and numbered words the AI names off-topic / repeated / flubbed cuts of
                                                         **(semantic_task.ai_context(analysis, (semantic_task.parse_semantic_requirements(rm) or {}).get("kinds") or semantic_task.KINDS)
                                                            if semantic_task.parse_semantic_requirements(rm) is not None else {}),
                                                         **(chapters_task.ai_context(analysis, (chapters_task.parse_chapter_requirements(rm) or {}).get("min_seconds"))
                                                            if chapters_task.parse_chapter_requirements(rm) is not None else {}),
                                                         # ADR-138: the numbered segments (with their ends) the AI names clips by, and the highlight signals
                                                         **(shorts_task.ai_context(analysis, shorts_task.parse_shorts_requirements(rm))
                                                            if shorts_task.parse_shorts_requirements(rm) is not None else {})} or None)
        decisions = decide(reqs, intent, analysis, inferences, rules, caps, self.registry, tool_supports=router.supports, explicit_providers=explicit, default_providers=default,
                           mic_channel_ok=self._mic_extract_ok(router, tools) if mic_task.MICS_KEY in rm else None,
                           mic_track_ok=self._mic_track_ok(router, tools) if mic_task.TRACKS_KEY in rm else None)
        dropped: List[Dict[str, Any]] = []
        if suppressed:
            keys = {(s["subject"], s.get("asset_id"), s.get("key")) for s in suppressed}
            keep = []
            for dcs in decisions:
                # ADR-142: one decision per cut of a source (suppress_key); ADR-160: one per retake candidate (candidate): a rejected one is that one
                if (dcs.subject, dcs.params.get("asset_id"), dcs.params.get("suppress_key") or dcs.params.get("candidate")) in keys:
                    dropped.append({"subject": dcs.subject, "asset_id": dcs.params.get("asset_id"), "decision": dcs.decision})
                else:
                    keep.append(dcs)
            # ADR-187: the hyperframes-skill clip and the element that places it are one ask on a subject: rejecting either drops the other
            pair = {x["asset_id"] for x in dropped if x["subject"] in (HTML_LAYER_SUBJECT, "graphics.rendered_layer")}
            orphans = [x for x in keep if x.params.get("asset_id") in pair and (x.subject == HTML_LAYER_SUBJECT or (
                x.subject == "graphics.rendered_layer" and (x.params.get("parameters") or {}).get("layer") == html_layer_id(x.params["asset_id"])))]
            dropped += [{"subject": x.subject, "asset_id": x.params["asset_id"], "decision": x.decision} for x in orphans]
            decisions = [x for x in keep if x not in orphans]
            # ADR-139: in a paper edit a rejected pick cuts its line: the assembly in script order goes on without it
            cut = {x["asset_id"] for x in dropped if x["subject"] == "takes.pick"}
            for dcs in decisions:
                if cut and dcs.subject == "video.concat" and dcs.params.get("script_order") and len([a for a in dcs.params["inputs"] if a not in cut]) >= 2:
                    keep_ids = [a for a in dcs.params["inputs"] if a not in cut]
                    dcs.params["inputs"] = keep_ids
                    dcs.params["cut_lines"] = sorted(cut)
                    live = {x.id for x in decisions if x.subject == "takes.pick"}
                    dcs.params["picks"] = [i for i in dcs.params.get("picks") or [] if i in live]
                    dcs.decision = "concat " + " + ".join(keep_ids) + " → programme (the picked take of each line, in script order; a rejected line cut)"
        precision = rm.get("edit.precision")
        cache_req = rm.get("edit.segment_cache")   # ADR-099
        plan = build_plan(decisions, analysis, tools=tools, version=plan_version, frame_accurate=bool(precision and precision.value == "frame"), project_id=project_id,
                          precision=precision.value if precision is not None and precision.provenance != "DEFAULT" else None,
                          segment_cache=bool(cache_req is not None and cache_req.provenance != "DEFAULT" and cache_req.value in (True, "true", "yes", "on", "1")),
                          constraints=[r.to_dict() for r in rules.all_rules if r.hard], objective=f"{intent.primary} ({profile.name})", inferences=inferences,
                          audio_production=bool(parse_audio_requirements(rm)["production"]), qc_tolerance_lu=float(rules.get("audio.loudness.tolerance_lu", 2.0)))
        return reqs, intent, inferences, decisions, plan, dropped, contexts

    @staticmethod
    def _mic_extract_ok(router: Any, tools: Dict[str, str]) -> Optional[bool]:
        """ADR-134: whether the engine tool the registry chose for mic_extract publishes --channel and --sample-rate (None: not known here)."""
        tool = tools.get(mic_task.EXTRACT_SKILL)
        ad = router.adapter_for(tool) if tool else None
        skill = getattr(ad, "skill", None)
        if skill is None or not hasattr(skill, "catalog_check"):
            return None
        try:
            chk = skill.catalog_check()
        except Exception:   # noqa: BLE001 -- an unreadable contract is "not known here"; the step is refused at run time instead
            return None
        if getattr(chk, "status", "") != "checked":
            return None
        name = tool.split("/", 1)[1]
        return bool(chk.offers(name, "channel") and chk.offers(name, "sample_rate"))

    @staticmethod
    def _mic_track_ok(router: Any, tools: Dict[str, str]) -> Optional[bool]:
        """ADR-134: whether the engine audio-production writes language tracks with publishes audio --track (4.x); None: not known here."""
        tool = tools.get(mic_task.EXTRACT_SKILL)
        skill = getattr(router.adapter_for(tool) if tool else None, "skill", None)
        if skill is None or not hasattr(skill, "offers_flag"):
            return None
        try:
            return bool(skill.offers_flag(tool.split("/", 1)[1], "--track"))
        except Exception:   # noqa: BLE001 -- not known here; audio-production refuses the step itself
            return None

    def _ai_inferences(self, analysis: AnalysisResult, rules, prior_ai=None, request_text: str = "", intent: str = "", extra_intents: Optional[List[str]] = None,
                       extra_context: Optional[Dict[str, Any]] = None, edit_view: Optional[Dict[str, Any]] = None) -> List[Inference]:
        """AI reasoning boundary. Recorded AI inferences (a revision) are reused: revising never spends AI calls. A provider
        failure is an AI-domain incident recorded in analysis.warnings and provenance.ai_calls; the plan stays deterministic.
        The user's own request text and the resolved intent go along as context (ADR-049) so the provider can weigh what
        was asked for; they inform recommendations only -- explicit requirements still come from extract_requirements()."""
        if prior_ai is not None:
            return list(prior_ai)
        if not self.provider.available():
            return []
        intents = [sp.name for sp in self.registry.all() if sp.implemented and ("artifact" in sp.outputs or "qa" in sp.outputs)]
        intents += [x for x in (extra_intents or []) if x not in intents]   # ADR-053: `take_selection` (prefer one take of a line) while takes are being picked
        reasoner = AIReasoner(self.provider, max_calls=int(rules.get("analysis.budget.max_ai_calls", DEFAULT_MAX_AI_CALLS)), calls=self._ai_calls)
        try:
            ctx = {"strategy": analysis.strategy, "intent": intent, "request_text": (request_text or "")[:2000], **(extra_context or {})}
            resp = reasoner.ask(build_request(analysis, intents, ctx, edit_view=edit_view))
        except AIProviderError as e:
            analysis.warnings.append(f"ai: provider {self.provider.name} failed ({e.kind}); plan is deterministic only")
            return []
        infs, warns = to_inferences(resp, analysis, intents)
        analysis.warnings.extend(warns)
        return infs

    def _fill(self, ir: ProjectIR, request: Request, profile, rules, analysis: AnalysisResult, plan_version: int, suppressed=None, prior_ai=None):
        reqs, intent, inferences, decisions, plan, dropped, contexts = self._reason(request, profile, rules, analysis, suppressed, prior_ai, project_id=ir.doc["project"]["id"], plan_version=plan_version)
        d = ir.doc
        d["request"] = request.to_dict()
        d["requirements"] = [r.to_dict() for r in reqs]
        d["source"] = {"agent_version": __version__, "tool_versions": self.tool_versions(), "generator": "video-agent plan"}
        d["assets"] = {a.id: a.to_dict() for a in analysis.assets}
        for aid_, mics_ in self._declared_microphones(reqs, analysis).items():   # ADR-134: written only when declared, so an unchanged request keeps its plan hash
            d["assets"][aid_]["microphones"] = mics_
        d["analysis"] = {"observations": [o.to_dict() for o in analysis.observations], "inferences": [i.to_dict() for i in inferences], "strategy": analysis.strategy,
                         "budget": {**(analysis.budget or {}), "requested_strategy": rules.get("analysis.strategy")},
                         "warnings": analysis.warnings, "tool_calls": analysis.tool_calls, "analyses": analysis.analyses,
                         "contexts": [c.to_dict() for c in contexts]}   # ProductionContexts: the situation per timeline scope (references only)
        view_ = edit_view_task.view_for(analysis, requirement_map(reqs))
        if view_ is not None:   # ADR-143: written only when asked for, so an unchanged request keeps its plan hash
            d["analysis"]["edit_view"] = view_
        d["intent"] = intent.to_dict()
        d["constraints"] = [r.to_dict() for r in rules.all_rules if r.hard]
        d["policy"] = rules.to_dict()
        d["decisions"] = [x.to_dict() for x in decisions]
        d["plan"] = plan["plan"]   # ProductionPlan (steps / outputs / evidence / constraints / provenance); status derived below
        for a in analysis.assets:   # default temporal grouping: one session per asset (explicit domain object, not a production plan)
            ses = session_for_asset(d["project"]["id"], a, analysis.timeline.events)
            if ses:
                analysis.timeline.add_session(ses)
        d["timeline"] = analysis.timeline.to_dict()
        d["video"] = {"operations": plan["video_ops"]}
        if plan.get("ai_generated"):   # ADR-099: the inputs declared AI-generated; written only when declared, so an unchanged request keeps its plan hash
            d["video"]["ai_generated"] = plan["ai_generated"]
        d["audio"] = {"operations": plan["audio_ops"]}
        if plan.get("take_crossfade"):   # ADR-054: the join crossfades of a take assembly; written only when planned
            d["audio"]["take_crossfade"] = plan["take_crossfade"]
        if plan.get("automix"):   # ADR-134: the clips' microphones mixed (and their language tracks); written only when planned
            d["audio"]["automix"] = plan["automix"]
        # finishing sections (ADR-031) and the QC gate (ADR-032): written only when planned, so an unchanged request keeps its plan hash
        d["captions"] = {"operations": plan["captions_ops"]} if plan.get("captions_ops") else {}
        d["graphics"] = {"operations": plan["graphics_ops"]} if plan.get("graphics_ops") else {}
        d["color"] = {"operations": plan["color_ops"]} if plan.get("color_ops") else {}
        if plan.get("speech_ops"):   # ADR-085: dubbing; written only when planned (no empty section), so an unchanged request keeps its plan hash
            d["speech"] = {"operations": plan["speech_ops"]}
        else:
            d.pop("speech", None)
        d["delivery"] = {"targets": plan["delivery"], "naming": profile.data.get("naming", "")}
        if plan.get("timelines"):   # ADR-052: written only when planned, so an unchanged request keeps its plan hash
            d["delivery"]["timelines"] = plan["timelines"]
        if plan.get("publish"):   # ADR-087: the approved upload's platform / target / metadata; written only when planned
            d["delivery"]["publish"] = plan["publish"]
        if plan.get("nle"):   # ADR-089: nle-bridge hand-off; written only when planned
            d["delivery"]["nle"] = plan["nle"]
        shorts_rec = shorts_task.shorts_record(decisions)
        if shorts_rec:   # ADR-138: the set of vertical clips; written only when planned, so an unchanged request keeps its plan hash
            d["delivery"]["shorts"] = shorts_rec
        if plan.get("chapters"):   # ADR-137: chapters from the transcript; written only when planned, so an unchanged request keeps its plan hash
            d["delivery"]["chapters"] = plan["chapters"]
        d["qa"]["thresholds"]["loudness_tolerance_lu"] = float(rules.get("audio.loudness.tolerance_lu", 2.0))
        if (plan.get("qc") or {}).get("enabled"):
            d["qa"]["qc"] = plan["qc"]
        else:
            d["qa"].pop("qc", None)
        if plan.get("documents"):   # ADR-095: written only when planned, so an unchanged request keeps its plan hash
            d["qa"]["documents"] = plan["documents"]
        else:
            d["qa"].pop("documents", None)
        qcc = qc_checks_task.parse_qc_check_requirements({r.key: r.value for r in reqs if r.provenance == "USER"})
        for key, rec in (("stinger_check", qcc["stinger"]), ("loop_seam_check", qcc["loop_seam"])):   # ADR-112: written only when asked, so an unchanged request keeps its plan hash
            if rec:
                d["qa"][key] = rec
            else:
                d["qa"].pop(key, None)
        tv = verify_task.parse_verify_requirements({r.key: r.value for r in reqs if r.key.startswith(verify_task.PREFIX) and r.provenance == "USER"})
        if tv:   # ADR-110: the post-render transcript check; written only when asked for, so an unchanged request keeps its plan hash
            d["qa"]["transcript_verify"] = tv
        else:
            d["qa"].pop("transcript_verify", None)
        # allowed input roots: the media inputs' directories and, for an overlay / LUT / graphics image or clip / QC reference, the file's directory (all named by the user)
        images = [op["image"] for op in plan["video_ops"] if op.get("type") in ("video.overlay", "video.image_insert") and op.get("image")]   # ADR-070: the joined still too
        images += [op["stinger"] for op in plan["video_ops"] if op.get("type") == "video.concat" and op.get("stinger")]   # ADR-099: the stinger file
        images += [op["layer"] for op in plan.get("graphics_ops") or [] if op.get("layer")] \
            + [op[k] for op in plan.get("graphics_ops") or [] if op.get("type") == HTML_LAYER_SUBJECT for k in ("font", "request") if op.get(k)] \
            + [f for op in plan.get("graphics_ops") or [] for f in ((op.get("options") or {}).get("themes") or {}).values()]   # ADR-102: the layer clip, the theme files
        images += [op["reference_path"] for op in plan.get("color_ops") or [] if op.get("reference_path")]   # ADR-100: MATCH_CAMERA's reference video
        images += [op["config"] for op in plan.get("color_ops") or [] if op.get("config") and not str(op["config"]).startswith("ocio://")]   # ADR-100: a .ocio file
        images += [op["lut"] for op in plan.get("color_ops") or [] if op.get("lut")] + [op[ref] for op in plan.get("graphics_ops") or [] for ref in ("image", "video") if op.get(ref)] \
            + [op["logo"]["image"] for op in plan.get("graphics_ops") or [] if isinstance(op.get("logo"), dict) and op["logo"].get("image")]   # ADR-088: a thumbnail's logo
        images += [op["batch"]["csv"] for op in plan.get("graphics_ops") or [] if isinstance(op.get("batch"), dict)]   # ADR-104: the batch table
        images += [t["logo"]["image"] for op in plan.get("graphics_ops") or [] if isinstance(op.get("batch"), dict) for t in op["batch"]["targets"] if t.get("logo")]
        images += [f for op in plan.get("speech_ops") or [] for f in dub_user_files(op)]   # ADR-085: the user's cues / reference voice / consent record
        images += [plan["qc"]["reference"]["path"]] if ((plan.get("qc") or {}).get("enabled") and (plan["qc"].get("reference") or {}).get("path")) else []   # ADR-058: the QC master
        images += [op[k] for op in plan["video_ops"] if op.get("type") == "video.measured_motion" for k in ("captions", "options", "font_file", "words", "emphasis") if op.get(k)]   # ADR-093 / ADR-171
        images += [str(Path(op["project"]) / "package.json") for op in plan["video_ops"] if op.get("type") == "video.measured_motion"]
        images += [(m_.get("source") or {}).get("path") for a_ in d["assets"].values() for m_ in a_.get("microphones") or []
                   if (m_.get("source") or {}).get("kind") == "file"]   # ADR-134: the microphone files
        images += [doc["path"] for doc in plan.get("documents") or []]   # ADR-095: the document artifacts-skill verifies
        images += [str(Path(op["library"]) / "sound-library.json") for op in plan["audio_ops"] if op.get("type") == "audio.bgm" and op.get("library")]   # ADR-092: the library folder
        images += [str(Path(op["library"]) / "sound-library.json") for op in plan["video_ops"] if op.get("type") == "video.sfx" and op.get("library")]   # ADR-177: the effects library
        d["execution"]["allowed_inputs"] = sorted({str(Path(p).resolve().parent) for p in list((request.args or {}).get("inputs", [])) + images})
        d["execution"]["recovery_policy"]["max_attempts"] = int(rules.get("execution.recovery.max_attempts", 2))
        self._plan_chunks(ir, (request.args or {}).get("chunk_seconds"))   # ADR-135: after the plan's steps, before its hash
        d["provenance"].update({"source_hashes": {a.id: a.hash for a in analysis.assets}, "profile_version": profile.version,
                                "skill_versions": {s.name: s.version for s in self.registry.all() if s.phase == 1}, "tool_versions": d["source"]["tool_versions"],
                                "ai_calls": list(self._ai_calls), "ai_provider": self.provider.describe() if self.provider.available() else None})
        ir.refresh_plan_status()
        ir.finalize_hash()
        return dropped

    @staticmethod
    def _declared_microphones(reqs: List[Any], analysis: AnalysisResult) -> Dict[str, List[Dict[str, Any]]]:
        """ADR-134: `assets[<id>].microphones` -- each declared microphone on the clip it belongs to, a file with its sha256."""
        try:
            req = mic_task.parse_requirements(requirement_map(reqs))
        except Exception:   # noqa: BLE001 -- refused earlier with its reason (the --set gate); nothing is declared then
            return {}
        if req is None:
            return {}
        from .tools.skill_process import sha256_file
        out: Dict[str, List[Dict[str, Any]]] = {}
        for m_ in req["microphones"]:
            a_, _ = mic_task.clip_of(m_, analysis.assets)
            if a_ is not None:
                out.setdefault(a_.id, []).append(mic_task.declared(m_, sha256_file(m_["path"]) if "path" in m_ else None))
        return out

    # ---- review workflow
    def approve(self, ir: ProjectIR, ir_path: str, ids: List[str], who: Optional[str] = None, reason: str = "") -> Dict[str, Any]:
        who = who or _default_who()
        if ir.rejected_cited():
            raise ValueError("plan cites REJECTED decisions; run `revise` before approving")
        done = ir.approve(ids, who, reason)
        save_ir(ir, ir_path)
        return {"approved": done, "pending": [d["id"] for d in ir.pending_confirmations()], "plan_version": ir.version,
                "approved_plan_version": ir.doc["revision"]["approved_plan_version"], "renderable": not ir.needs_reapproval() and not ir.pending_confirmations()}

    def reject(self, ir: ProjectIR, ir_path: str, ids: List[str], reason: str, who: Optional[str] = None) -> Dict[str, Any]:
        who = who or _default_who()
        done = ir.reject(ids, who, reason)
        if not done:
            raise ValueError("no decision matched (already rejected, blocked, or unknown id)")
        save_ir(ir, ir_path)
        return {"rejected": done, "reason": reason, "by": who, "plan_version": ir.version, "cited_operations": len(ir.rejected_cited()),
                "hint": "run `video-agent revise <project>` to produce the next plan version without the rejected operations"}

    @staticmethod
    def _recorded_requirement_values(old: Dict[str, Any]) -> Dict[str, Any]:
        """The requirement values the plan was made with, as revise merges them: the recorded preferences, the brief's keys (none once its
        reading is rejected), then the explicit keys."""
        args = (old.get("request") or {}).get("args") or {}
        brief_record = args.get("brief")
        if brief_record and any(d["status"] == "REJECTED" and d["subject"] == brief_task.SUBJECT for d in old.get("decisions") or []):
            brief_record = {**brief_record, "rejected": True}
        recorded_prefs = args.get("preferences") or {}
        pref_values = {k: (recorded_prefs.get("values") or {})[k] for k in recorded_prefs.get("applied") or [] if k in (recorded_prefs.get("values") or {})}
        return {**pref_values, **brief_task.values_of(brief_record), **(args.get("requirements") or {})}

    def revise(self, ir: ProjectIR, ir_path: str, feedback: str = "", user_requirements: Optional[Dict[str, Any]] = None, who: Optional[str] = None,
               ai_recommendations: Optional[List[Dict[str, Any]]] = None, ai_model: str = "host-chat", editor_timeline: Optional[str] = None,
               editor_subject: Optional[str] = None, scope: Optional[str] = None, scope_by: Optional[str] = None, channel: Optional[str] = None,
               review_nudges: Optional[List[Dict[str, Any]]] = None, relative: bool = True) -> Dict[str, Any]:
        """Plan v(n) → v(n+1): re-plan from the recorded analysis with the rejections and feedback applied. v(n) is snapshotted
        first and never modified; rejected decisions are carried into v(n+1) as history (status REJECTED, no operations).
        ai_recommendations (ADR-050): the answer of the chat model the agent runs in to the brief `plan --ai-brief` returned.
        It replaces the recorded AI inferences and goes through the same validation as any provider's; the recorded analysis
        keeps every asset / observation / event id the brief named, which is why this is a revision and not a new plan.
        editor_timeline (ADR-098): the OTIO / FCP7 XML / EDL an NLE gave back for the subject's timeline; nle-bridge diff measures it against this
        plan, the reading is recorded as an `nle.diff` observation, and the changed cuts become CONFIRM `timeline.editor_cut` decisions."""
        if ir.doc["project"].get("kind") == offload_task.PROJECT_KIND:
            raise ValueError("an offload plan is not revised: reject it, then plan the card again with the destinations you want (ADR-066)")
        if ir.doc["project"].get("kind") == blank_task.PROJECT_KIND:
            raise ValueError("a plan with no source media is not revised: reject it, then plan again with the brief, copy and slots you want (ADR-151)")
        who = who or _default_who()
        editor_obs = self._read_editor_timeline(ir, ir_path, editor_timeline, editor_subject) if editor_timeline else None
        if editor_obs is not None and not (feedback or user_requirements or ai_recommendations is not None):
            from .agent.editor_timeline import is_noop
            if is_noop(editor_obs.data):   # nothing recorded: the plan already has the editor's cuts
                return {"version": ir.version, "created": False, "diff": plan_diff(ir.doc, ir.doc), "dropped_proposals": [], "feedback_ids": [],
                        "reason": "the editor's timeline has the plan's cuts (nothing to revise)", "editor": self._editor_report(editor_obs)}
        # ADR-111: the feedback's scope (this_video by default; a wider one from an AI is a candidate) and the project's channel
        channel_set = False
        if channel is not None:
            ch = prefs_task.check_channel(channel)
            cur = ir.doc["project"].get("channel_id")
            if cur and cur != ch:
                raise ValueError(f"this project belongs to channel {cur!r}; its channel is not changed by a revision (plan the source again for {ch!r})")
            channel_set = cur != ch
            ir.doc["project"]["channel_id"] = ch
        if (scope is not None or scope_by is not None) and not (feedback or user_requirements):
            raise ValueError("--scope belongs to feedback: give --feedback and / or --set")
        scope_fields = prefs_task.feedback_scope(scope, scope_by, ir.doc["project"].get("channel_id")) if (feedback or user_requirements) else {}
        old = json.loads(json.dumps(ir.doc))
        # ADR-181 / ADR-182: relative words ("もっと速く") against this version's own values, references ("さっきの", "2つ前の") against the plan
        # versions and renders; what cannot be resolved is a question back, and nothing is recorded or revised
        rel = self._resolve_relative(old, ir_path, feedback) if feedback and relative else None
        if rel is not None and user_requirements:   # the explicit keys say what to change: a relative word with no target of its own is not asked about
            rel.set_aside([q for q in rel.questions if q.get("kind") == "relative"])
        if rel is not None and rel.questions:
            return {"version": ir.version, "created": False, "status": "needs_answers", "questions": rel.questions, "diff": plan_diff(old, old), "dropped_proposals": [],
                    "feedback_ids": [], "reason": "the feedback names something this plan cannot resolve: " + "; ".join(q["question"] for q in rel.questions)}
        if rel is not None and not rel.matched:
            rel = None
        explicit_requirements = dict(user_requirements or {})
        if rel is not None and rel.set:
            user_requirements = {**rel.carry, **rel.set, **explicit_requirements}   # an explicit --set of the same key wins over the relative step
        # how the new shorts.* / delivery.chapters.* keys go together is checked on the revision's effective keys: a refinement goes with the
        # switch or count the plan already has (each value is still range-checked); a new plan still needs both
        _check_requirement_keys(user_requirements or {}, base=self._recorded_requirement_values(old))
        self._check_provider_requirements(user_requirements or {})
        transcribe_task.check_revision((old["request"].get("args") or {}).get("requirements") or {}, user_requirements or {})   # ADR-113: recognition is the plan's
        fb_ids: List[str] = []
        duplicate_feedback = False
        if feedback or user_requirements:
            same = [f for f in ir.doc["revision"]["feedback"] if f["plan_version"] == ir.version and f["text"] == (feedback or "") and (f.get("structured") or None) == (user_requirements or None)]
            if same:
                duplicate_feedback = True   # identical feedback on the same version: recorded once, not twice
                fb_ids = [same[-1]["id"]]
            else:
                fb = {"id": new_id("fb"), "plan_version": ir.version, "target": "global", "text": feedback or "", "structured": user_requirements or None, "by": who, "at": now_iso(),
                      **scope_fields, **({"relative": rel.record()} if rel is not None else {})}
                ir.doc["revision"]["feedback"].append(fb)
                fb_ids.append(fb["id"])
        # merged requirements: previous explicit ones + new structured feedback; free text is appended to the request
        prev_req = dict((old["request"].get("args") or {}).get("requirements") or {})
        revert_doc = self._version_doc(old, ir_path, rel.revert_to) if rel is not None and rel.revert_to is not None else None
        if revert_doc is not None:   # ADR-182: the referenced version's explicit keys, exactly (so its plan hash comes back)
            prev_req = dict((revert_doc["request"].get("args") or {}).get("requirements") or {})
        for k in (rel.unset if rel is not None else []):   # ADR-181: a value back at its "unchanged" default leaves the plan
            if k not in explicit_requirements:
                prev_req.pop(k, None)
                default = relative_task.default_of(k)
                if default is not None and k in self._recorded_requirement_values(revert_doc or old):
                    prev_req[k] = default   # the value came from a preference or the brief: the default overrides it explicitly
        prev_req.update(user_requirements or {})
        brief_record = (old["request"].get("args") or {}).get("brief")
        rejected_brief = any(d["status"] == "REJECTED" and d["subject"] == brief_task.SUBJECT for d in old["decisions"])
        if brief_record and rejected_brief and not brief_record.get("rejected"):
            brief_record = {**brief_record, "rejected": True}   # ADR-061: a rejected reading of the brief contributes no keys from v(n+1) on
        _check_precision_conflict({**brief_task.values_of(brief_record), **prev_req})   # ADR-106: the effective keys (brief + explicit), not only the new ones
        qc_checks_task.parse_qc_check_requirements(prev_req)   # ADR-112: a revised limit goes with the switch / window / stinger / bed the plan already has
        raw = (old["request"].get("raw") or "")
        if revert_doc is not None:
            raw = revert_doc["request"].get("raw") or ""   # ADR-182: the referenced version's request text, so nothing new is read from the feedback
        elif feedback:
            raw = (raw + "\n" + feedback).strip()
        profile = load_profile(old["project"]["profile"]["name"])
        recorded_prefs = (old["request"].get("args") or {}).get("preferences") or {}   # ADR-111: the versions the plan used, never the store's newer ones
        pref_values = {k: (recorded_prefs.get("values") or {})[k] for k in recorded_prefs.get("applied") or [] if k in (recorded_prefs.get("values") or {})}
        # ADR-128: the entities the plan recorded (never the stores' newer content), applied to the effective revised requirements: the recorded
        # preferences and brief first, the explicit keys last, as the plan applied them
        effective = {**pref_values, **brief_task.values_of(brief_record), **prev_req}
        ent_rec = entities_task.revised_record((old["request"].get("args") or {}).get("entities"), effective, self.workspace)
        if effective.get(entities_task.EMPHASIS_KEY) == entities_task.EMPHASIS_VALUE and entities_task.EMPHASIS_KEY not in ((ent_rec or {}).get("rewrites") or {}):
            raise ValueError(f"{entities_task.EMPHASIS_KEY}=entities highlights the names in the entity memory this plan recorded, and it recorded none: plan again")
        rules = resolve_rules(SYSTEM_CONSTRAINTS + profile.rules + _request_rules(entities_task.requirement_values(ent_rec, {**pref_values, **brief_task.values_of(brief_record), **prev_req})))
        analysis = AnalysisResult.from_ir(old)
        if verify_task.parse_verify_requirements({k: v for k, v in prev_req.items() if k.startswith(verify_task.PREFIX)}) and not any(
                o.kind == "transcript" and any(isinstance(sg, dict) and isinstance(sg.get("words"), list) for sg in (o.data or {}).get("segments") or [])
                for o in analysis.observations):
            # ADR-110: a revision re-uses the recorded analysis, so the timed words the check compares with must already be there
            raise ValueError(f"{verify_task.KEY} compares the render with the source's words and their timings, which this plan did not measure: "
                             f"plan again with --set {verify_task.KEY}=true")
        if editor_obs is not None:
            analysis.observations.append(editor_obs)
        rejected = [d for d in old["decisions"] if d["status"] == "REJECTED"]
        suppressed = [{"subject": d["subject"], "asset_id": (d.get("params") or {}).get("asset_id"),
                       "key": (d.get("params") or {}).get("suppress_key") or (d.get("params") or {}).get("candidate")} for d in rejected]
        request = Request(raw=raw, received_at=old["request"]["received_at"], channel=old["request"]["channel"],
                          args={**(old["request"].get("args") or {}), "requirements": prev_req, "revised_at": now_iso(), **({"brief": brief_record} if brief_record else {}),
                                **({"entities": ent_rec} if ent_rec is not None else {}),
                                # ADR-144: every cut point the self-review has moved, round by round (the evidence is on each decision)
                                **({"review": {"nudges": [dict(n) for n in review_nudges], "rounds": max(int(n["round"]) for n in review_nudges)}} if review_nudges else {})})
        new_version = ir.version + 1
        fresh = ProjectIR.new(old["project"]["name"], old["project"]["profile"], self.workspace)
        fresh.doc["project"] = dict(old["project"])   # same project identity: sessions / events keep their deterministic ids across versions
        prior_ai = [Inference.from_dict(i) for i in old["analysis"].get("inferences") or [] if i.get("provenance") == "AI_GENERATED"]
        self._ai_calls = list(old["provenance"].get("ai_calls") or [])
        saved_provider, ai_warn_from = self.provider, len(analysis.warnings)
        if ai_recommendations is not None:
            from .providers.host import HostProvider
            self.provider, prior_ai = HostProvider(recommendations=ai_recommendations, model=ai_model), None
        try:
            dropped = self._fill(fresh, request, profile, rules, analysis, plan_version=new_version, suppressed=suppressed, prior_ai=prior_ai)
        finally:
            self.provider = saved_provider
        ai_report = None
        if ai_recommendations is not None:
            ai_report = {"accepted": [{"id": i["id"], "kind": i["kind"], "asset_id": i["asset_id"], "statement": i["statement"]}
                                      for i in fresh.doc["analysis"]["inferences"] if i.get("provenance") == "AI_GENERATED"],
                         "dropped": [w for w in analysis.warnings[ai_warn_from:] if str(w).startswith("ai:")], "model": ai_model}
        nd = fresh.doc
        # carry identity, history and the audit trail
        nd["project"] = old["project"]
        # ADR-034: the USER_DECISION events of every earlier version travel with the project as review history. Their evidence names
        # the decision of the version they reviewed; that decision is *not* an active v(n+1) decision (only REJECTED ones are carried,
        # nothing is re-approved), so the review records of v(n) are kept verbatim in revision.history[].reviews and the validator
        # resolves a historical citation there — never against the active decision set.
        nd["timeline"]["events"] += [e for e in old["timeline"]["events"] if e["type"] == "USER_DECISION"]
        nd["decisions"] = rejected + nd["decisions"]            # rejected decisions stay visible, with their reviews
        nd["execution"]["reviews"] = {k: v for k, v in (old["execution"].get("reviews") or {}).items() if k in {d["id"] for d in rejected}}
        nd["execution"]["approvals"] = {}
        nd["execution"]["allowed_inputs"] = sorted(set(old["execution"].get("allowed_inputs", [])) | set(nd["execution"].get("allowed_inputs") or []))   # + an overlay image's directory named in this revision
        nd["revision"] = {"feedback": list(ir.doc["revision"]["feedback"]), "history": list(old["revision"]["history"]), "approved_plan_version": None}
        nd["provenance"]["runs"] = list(old["provenance"].get("runs") or [])
        nd["provenance"]["source_hashes"] = old["provenance"]["source_hashes"]
        if old["provenance"].get("transcription_options"):   # ADR-113: the same recorded analysis, so the same record
            nd["provenance"]["transcription_options"] = old["provenance"]["transcription_options"]
        if ent_rec is not None:   # ADR-128: the uses of the recorded entity memory, in the plan summary
            nd["plan"]["summary"] += entities_task.summary_lines(ent_rec)
        view_new = nd["analysis"].get("edit_view")
        nd["analysis"] = {**old["analysis"], "inferences": nd["analysis"]["inferences"], "contexts": nd["analysis"].get("contexts") or []}   # same observations / analyses; the re-plan's inferences (AI ones reused) and contexts
        nd["analysis"].pop("edit_view", None)   # ADR-143: the view of this version's requirements, derived again from the same observations
        if view_new is not None:
            nd["analysis"]["edit_view"] = view_new
        if editor_obs is not None:   # ADR-098: the read-back is evidence of v(n+1) (v(n) and its snapshot stay as they were)
            nd["analysis"]["observations"] = list(old["analysis"]["observations"]) + [editor_obs.to_dict()]
        templates_task.reapply(fresh)   # ADR-170: the plan's recorded template floors apply to every version
        fresh.finalize_hash()
        diff = plan_diff(old, nd)
        applied_before = set(old["revision"]["history"][-1]["rejected_decision_ids"]) if old["revision"]["history"] else set()
        new_rejections = [d for d in rejected if d["id"] not in applied_before]
        for d in new_rejections:
            diff["summary"].insert(0, f"REJECTED {d['subject']}: {d['decision']} — {(old['execution'].get('reviews') or {}).get(d['id'], {}).get('reason', '')}")
        # a new version exists only when the plan actually changed or a new rejection was applied. Feedback that produces no
        # plan change is kept in revision.feedback (once) but never creates an empty version.
        if diff["empty"] and not new_rejections and ai_recommendations is None:   # an AI answer is always recorded as a version (ADR-050)
            if (fb_ids and not duplicate_feedback) or channel_set:
                save_ir(ir, ir_path)   # persist the recorded feedback (and a newly named channel) without a version bump
                self._log_corrections(ir, ir_path)
            if editor_obs is not None:
                return {"version": ir.version, "created": False, "diff": diff, "dropped_proposals": dropped, "feedback_ids": fb_ids,
                        "reason": "the editor's timeline has the plan's cuts (nothing to revise)", "editor": self._editor_report(editor_obs)}
            reason = ("feedback recorded but it changed nothing in the plan" + ("; the proposal it would re-enable was rejected earlier" if dropped else "")) if fb_ids else "no new feedback or rejections since the last revision"
            return {"version": ir.version, "created": False, "diff": diff, "reason": reason, "dropped_proposals": dropped, "feedback_ids": fb_ids,
                    **({"ai": ai_report} if ai_report is not None else {})}
        snap = snapshot_path(ir_path, ir.version)
        if not Path(snap).exists():
            Path(snap).write_text(json.dumps(old, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        render_reuse = self._render_to_reuse(nd, ir_path, rel)
        nd["revision"]["history"].append({"version": new_version, "from_version": ir.version, "created_at": now_iso(), "by": who, "feedback_ids": fb_ids,
                                          **({"relative": rel.record()} if rel is not None else {}), **({"render_reuse": render_reuse} if render_reuse else {}),
                                          "rejected_decision_ids": [d["id"] for d in rejected], "rejection_reasons": {d["id"]: (old["execution"].get("reviews") or {}).get(d["id"], {}).get("reason", "") for d in rejected},
                                          "dropped_proposals": dropped, "diff": diff, "plan_hash": fresh.plan_hash(), "ir_hash_before": old["provenance"].get("ir_hash"), "snapshot": snap,
                                          "reviews": json.loads(json.dumps(old["execution"].get("reviews") or {})),   # v(n)'s review records, verbatim (history, not approval)
                                          **({"editor_timeline": {"observation_id": editor_obs.id, "file": editor_obs.data["returned"]["file"],
                                                                  "sha256": editor_obs.data["returned"]["sha256"], "subject": editor_obs.asset_id}}
                                             if editor_obs is not None else {})})
        ir.doc = nd
        save_ir(ir, ir_path)
        self._log_corrections(ir, ir_path)
        return {"version": new_version, "created": True, "snapshot": snap, "diff": diff, "dropped_proposals": dropped, "pending": [d["id"] for d in ir.pending_confirmations()],
                **({"relative": rel.record()} if rel is not None else {}), **({"render_reuse": render_reuse} if render_reuse else {}),
                "hint": "review the diff, then `video-agent approve <project> --decision all` before rendering", **({"ai": ai_report} if ai_report is not None else {}),
                **({"editor": self._editor_report(editor_obs)} if editor_obs is not None else {})}

    def _version_doc(self, current: Dict[str, Any], ir_path: str, version: int) -> Dict[str, Any]:
        """ADR-182: plan version `version` of this project: the current document, or the snapshot a revision preserved."""
        if int(version) == int(current["plan"]["version"]):
            return current
        snap = snapshot_path(ir_path, int(version))
        if not os.path.isfile(snap):
            raise ValueError(f"plan v{version} of this project was not preserved ({snap} is missing): name another version")
        return json.loads(Path(snap).read_text(encoding="utf-8"))

    def _resolve_relative(self, old: Dict[str, Any], ir_path: str, feedback: str) -> Any:
        """ADR-181 / ADR-182: the feedback's relative words and references against this project's versions and renders (agent/relative.py)."""
        current = int(old["plan"]["version"])
        return relative_task.resolve(feedback, self._recorded_requirement_values(old), current, (old.get("provenance") or {}).get("runs") or [],
                                     version_requirements=lambda v: self._recorded_requirement_values(self._version_doc(old, ir_path, v)))

    def _render_to_reuse(self, nd: Dict[str, Any], ir_path: str, rel: Any) -> Optional[Dict[str, Any]]:
        """ADR-182: a revision back to an earlier version names that version's latest completed render when the new version executes the same
        operations (the same content hash: the plan hash without decision ids, which every version mints anew); `render` then reuses its
        operations (the per-operation reuse of `render --resume`, each output checked intact). Anything different names none."""
        if rel is None or rel.revert_to is None:
            return None
        want = relative_task.content_hash(nd)
        for run in reversed((nd.get("provenance") or {}).get("runs") or []):
            if run.get("status") != "COMPLETED" or not isinstance(run.get("plan_version"), int):
                continue
            try:
                doc = self._version_doc(nd, ir_path, run["plan_version"]) if run["plan_version"] != nd["plan"]["version"] else None
            except ValueError:
                continue
            if doc is None or plan_hash_of(doc) != run.get("plan_hash") or relative_task.content_hash(doc) != want:
                continue
            return {"job_id": run["job_id"], "plan_version": run["plan_version"], "plan_hash": run.get("plan_hash"), "content_hash": want,
                    "rule": relative_task.REFERENCE_RULE}
        return None

    def _read_editor_timeline(self, ir: ProjectIR, ir_path: str, returned: str, subject: Optional[str]) -> Observation:
        """ADR-098: `nle-bridge diff --timeline-out` of the returned timeline against this plan (the IR file as it is), read back into kept ranges
        (agent/editor_timeline.read_back) and recorded as one `nle.diff` observation of the subject. Refused (ValueError) before anything is written
        to the IR when nle-bridge-skill is missing, the plan has no timeline, nle-bridge fails, or the timeline cannot be read as kept ranges."""
        from .agent import editor_timeline as et
        from .tools.nle_bridge import TOOL_DIFF
        rec = et.timeline_record(ir.doc, subject)
        subject = str(rec["asset"])
        router = self.adapter(None)
        if not router.supports(TOOL_DIFF):
            raise ValueError("reading an editor's timeline back needs nle-bridge-skill (pip install -e . in a checkout of kajisho5/nle-bridge-skill, or "
                             "VIDEO_AGENT_NLE_BRIDGE_DIR); nothing was revised")
        returned = str(Path(returned).resolve())
        if not os.path.isfile(returned):
            raise ValueError(f"no such file: {returned}")
        out_dir = Path(self.workspace) / "editor" / str(ir.doc["project"]["id"]) / f"v{ir.version}_{new_id('rb').split('_', 1)[-1]}"
        res = router.measure(TOOL_DIFF, {"project": str(Path(ir_path).resolve()), "returned": returned, "subject": subject, "output_dir": str(out_dir)})
        if not res.ok:
            err = (res.data or {}).get("error") or {}
            raise ValueError(f"nle-bridge diff refused the returned timeline [{err.get('code')}]: {err.get('message') or res.stderr_tail}")
        try:
            rb = et.read_back(ir.doc, subject, res.data["diff"], res.data["timeline"])
        except et.EditorTimelineError as exc:
            raise ValueError(f"the editor's timeline is not read back: {exc}") from None
        data = dict(rb, returned=res.data["returned"], project={**res.data["project"], "plan_version": ir.version, "plan_hash": ir.plan_hash()},
                    files=res.data["files"], not_compared=list((res.data["diff"] or {}).get("not_compared") or []))
        sk = res.data["skill"]
        return Observation(kind=et.OBS_KIND, asset_id=subject, source=f"{TOOL_DIFF}@{sk['version']}", data=data, analyzer=f"{sk['id']}@{sk['version']}",
                           provenance="OBSERVED", skill=sk["id"], skill_version=str(sk["version"]), tool=TOOL_DIFF, fingerprint=str(res.data["returned"]["sha256"]),
                           parameters={"subject": subject, "returned": res.data["returned"]["file"], "commands": list(res.data.get("commands") or [])})

    @staticmethod
    def _editor_report(o: Observation) -> Dict[str, Any]:
        return {"observation_id": o.id, "subject": o.asset_id, "returned": o.data["returned"], "changed_sources": sorted(o.data["editor_keep"]),
                "summary": o.data["summary"], "warnings": o.data["warnings"], "markers": {k: len(v) for k, v in o.data["markers"].items()}}

    def validate(self, ir: ProjectIR, check_paths: bool = True):
        return validate_ir(ir, self.caps.resolve(), check_paths=check_paths, registry=self.registry, supports=self.adapter([]).supports)

    def dry_run(self, ir: ProjectIR) -> Dict[str, Any]:
        if ir.doc["project"].get("kind") == offload_task.PROJECT_KIND:   # ADR-066: what the approved offload would run (nothing is copied)
            return self._offload_dry_run(ir)
        if ir.doc["project"].get("kind") == blank_task.PROJECT_KIND:   # ADR-151: what the approved clip would run (nothing is rendered)
            return self._blank_dry_run(ir)
        job_dir = str(Path(self.workspace) / "jobs" / "<job_id>")
        ops, paths = compile_ir(ir, job_dir)
        adapter = self.adapter(ir.doc["execution"].get("allowed_inputs") or None)
        previews = []
        for op in ops:
            try:
                cmd = adapter.preview(op, paths)
            except Exception as exc:  # noqa: BLE001
                cmd = [f"<cannot build command: {exc}>"]
            previews.append({"op": op.id, "tool": op.tool, "kind": op.kind, "args": op.args, "inputs": [paths.get(i, i) for i in op.inputs], "outputs": [paths.get(o, o) for o in op.outputs], "command": cmd, "decisions": op.decision_ids})
        needed = sorted({c for step in ir.doc["plan"]["steps"] for c in self.registry.get(step["skill"]).required_capabilities}) if ir.doc["plan"]["steps"] else []
        caps = self.caps.resolve()
        total = sum((a.get("technical") or {}).get("duration") or 0 for a in ir.doc["assets"].values())
        reencodes = sum(1 for op in ops if op.skill == "delivery_export") + sum(1 for op in ops if (op.skill == "silence_cleanup" and op.args.get("accurate")) or (op.skill == "video_trim" and op.args.get("precision") == "frame"))
        return {"operations": previews, "required_capabilities": {c: caps[c].status if c in caps else "UNKNOWN" for c in needed},
                "expected_outputs": [paths[o] for op in ops for o in op.outputs], "risks": [d["subject"] + ": " + d["risk"] for d in ir.doc["decisions"] if d["risk"] != "LOW"],
                "warnings": self.validate(ir).warnings + ir.doc["analysis"].get("warnings", []), "pending_confirmations": [d["id"] for d in ir.pending_confirmations()], "blocked": [d["id"] for d in ir.blocked()],
                "estimate": {"source_seconds": round(total, 1), "full_reencodes": reencodes, "note": "processing time ≈ source duration × re-encodes on a laptop CPU (see ffmpeg-skill devices.md)"}}

    def _blank_dry_run(self, ir: ProjectIR) -> Dict[str, Any]:
        from .models import Operation
        step = ir.doc["plan"]["steps"][0]
        spec = ir.doc["execution"]["blank"]
        router = self.adapter(ir.doc["execution"].get("allowed_inputs") or [])
        ext = {"h264": ".mp4", "vp9": ".webm", "prores": ".mov"}[spec["codec"]]
        out_path = str(Path(self.workspace) / "jobs" / "<job_id>" / "ops" / "blank" / (f"blank_scene{ext}" if spec["engine"] == "hyperframes" else "blank_scene.mp4"))
        op = Operation(tool=step.get("tool") or "", args=blank_task.op_args(spec), inputs=list(step.get("inputs") or []), outputs=[blank_task.OUT_ID], kind="transform", id=blank_task.OP_ID, skill=step["skill"])
        try:
            cmd = router.preview(op, {blank_task.OUT_ID: out_path}) if step.get("tool") and router.supports(step["tool"]) else ["<no tool: the renderer is not available here>"]
        except Exception as exc:  # noqa: BLE001
            cmd = [f"<cannot build command: {exc}>"]
        caps = self.caps.resolve()
        return {"operations": [{"op": blank_task.OP_ID, "tool": step.get("tool"), "kind": "transform", "args": op.args, "inputs": [], "outputs": [out_path], "command": cmd, "decisions": step["decision_ids"]}],
                "required_capabilities": {c: caps[c].status if c in caps else "UNKNOWN" for c in self.registry.get(step["skill"]).required_capabilities},
                "expected_outputs": [out_path], "risks": [d_["subject"] + ": " + d_["risk"] for d_ in ir.doc["decisions"] if d_["risk"] != "LOW"],
                "warnings": self.validate(ir).warnings + ir.doc["analysis"].get("warnings", []), "pending_confirmations": [d_["id"] for d_ in ir.pending_confirmations()],
                "blocked": [d_["id"] for d_ in ir.blocked()],
                "estimate": {"frames": int(round(spec["duration"] * 30)), "note": "the renderer captures every frame in a headless browser: about the clip's length in minutes on a laptop"}}

    def _offload_dry_run(self, ir: ProjectIR) -> Dict[str, Any]:
        from .models import Operation
        step = next(st for st in ir.doc["plan"]["steps"] if st["skill"] == offload_task.SKILL)
        p = step["params"]
        args = {"source": p["source"], "destinations": list(p["destinations"]), "hash": p.get("hash", "sha256"), "name_by": p.get("name_by", "folder"), "dry_run": False}
        args.update({k: p[k] for k in ("project", "reel") if p.get(k)})
        router = self.adapter([])
        cmd = router.preview(Operation(tool=step["tool"], args=args, inputs=[], outputs=[], kind="transform", id=offload_task.OP_ID), {}) if step.get("tool") and router.supports(step["tool"]) else ["<no tool: ingest-skill is not available here>"]
        caps = self.caps.resolve()
        plan_obs = next((o["data"] for o in ir.doc["analysis"]["observations"] if o["kind"] == offload_task.PLAN_OBS_KIND), {})
        return {"operations": [{"op": offload_task.OP_ID, "tool": step.get("tool"), "kind": "transform", "args": args, "inputs": [p["source"]], "outputs": list(p.get("roots") or []),
                                "command": cmd, "decisions": step["decision_ids"]}],
                "required_capabilities": {c: caps[c].status if c in caps else "UNKNOWN" for c in self.registry.get(offload_task.SKILL).required_capabilities},
                "expected_outputs": list(p.get("roots") or []), "risks": [d["subject"] + ": " + d["risk"] for d in ir.doc["decisions"] if d["risk"] != "LOW"],
                "warnings": self.validate(ir).warnings + ir.doc["analysis"].get("warnings", []), "pending_confirmations": [d["id"] for d in ir.pending_confirmations()],
                "blocked": [d["id"] for d in ir.blocked()],
                "estimate": {"files": plan_obs.get("files"), "bytes": plan_obs.get("bytes_total"), "note": "the card is read once per file; each destination is written and read back"}}

    def _preflight_tooling(self, ir: ProjectIR, router: ToolRouter) -> List[Dict[str, Any]]:
        """ADR-126: the tooling part of the preflight -- the validator's capability check (the capability resolver), every step's tool
        executable here, and the tool versions the plan recorded against the installed ones."""
        out: List[Dict[str, Any]] = []
        rep = validate_ir(ir, self.caps.resolve(), check_paths=False, registry=self.registry, supports=router.supports)
        for e in rep.errors:
            if e.startswith("required capability MISSING: "):
                out.append({"code": "CAPABILITY_MISSING", "severity": "error", "message": e, "field": "capabilities." + e.split(": ", 1)[1]})
            else:
                out.append({"code": "PLAN_INVALID", "severity": "error", "message": e, "field": "plan"})
        for w in rep.warnings:
            if w.startswith("capability "):
                out.append({"code": "CAPABILITY_DEGRADED", "severity": "warning", "message": w, "field": "capabilities." + w.split(" ")[1]})
        for n, st in enumerate(ir.doc["plan"]["steps"]):
            tool = st.get("tool")
            if tool and not router.supports(tool):
                out.append({"code": "TOOL_UNAVAILABLE", "severity": "error", "message": f"step {st.get('id') or n} ({st['skill']}): its tool {tool} is not executable here; "
                            "run `video-agent doctor` / `video-agent skills`", "field": f"plan.steps[{n}].tool"})
        recorded = (ir.doc.get("source") or {}).get("tool_versions") or {}
        try:
            now = self.tool_versions()
        except Exception:  # noqa: BLE001 -- a version that cannot be read is not a reason to refuse; the capability check above covers absence
            now = {}
        for name, v in sorted(recorded.items()):
            if name in now and str(now[name]) != str(v):
                out.append({"code": "TOOL_VERSION_CHANGED", "severity": "warning", "message": f"{name} was {v} when the plan was made and is {now[name]} now "
                            "(completed operations of an earlier job are not reused across the change)", "field": f"source.tool_versions.{name}"})
        return out

    def _plan_chunks(self, ir: ProjectIR, chunk_seconds: Optional[float]) -> Optional[Dict[str, Any]]:
        """ADR-135 (roadmap step 23): render a long programme's delivery chunk by chunk (`chunked_render`), or say in the warnings why not."""
        d = ir.doc
        d.pop("chunked_render", None)
        try:
            router = self.adapter(None)
            supports = router.supports
        except Exception:   # no engine here: nothing can be chunked, and the plan's other checks say why
            def supports(tool: str) -> bool:
                return False
        got = chunks_task.plan_chunks(d, chunk_seconds, supports)
        if got["warning"]:
            d["analysis"].setdefault("warnings", []).append(got["warning"])
        rec = got["record"]
        if rec is not None:
            d["chunked_render"] = rec
            d["plan"]["summary"].append(chunks_task.summary_line(rec))
        return rec

    def check_plan_options(self, user_requirements: Dict[str, Any], chunk_seconds: Optional[float] = None) -> None:
        """The refusals `plan` makes of its keys and options before any analysis (ADR-136: `follow` makes them before it waits)."""
        explicit = dict(user_requirements or {})
        _check_requirement_keys(explicit)
        self._check_provider_requirements(explicit)
        chunks_task.check_chunk_seconds(chunk_seconds)

    def follow_recording(self, recording: str, **kw: Any) -> Dict[str, Any]:
        """ADR-136: follow a recording still being written through media-analysis-skill `follow` until it is complete (agent/follow.py).
        Keyword arguments are follow_task.follow's (interval, settle, marker, final, kind, max_wait, once, emit, clock, sleep)."""
        from .tools.ffmpeg_skill.adapter import run_process_group
        skill = locate_media_analysis(self.media_analysis_dir)
        run = None
        if skill is not None:
            def run(argv: List[str], timeout: float) -> "tuple[int, str, str]":
                old = {k: os.environ.get(k) for k in skill.env}
                try:
                    for k, v in skill.env.items():   # as the adapter does: the checkout's src on PYTHONPATH, the rest of the environment kept
                        os.environ[k] = v if k != "PYTHONPATH" or not old.get(k) else v + os.pathsep + old[k]
                    return run_process_group(list(skill.command) + argv, timeout)
                finally:
                    for k, v in old.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
        return follow_task.follow(run, recording, self.workspace, **kw)

    def apply_deadline_after(self, ir: ProjectIR, after: str, follow_rec: Dict[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
        """ADR-136: a deadline N after the recording ended (ADR-133's estimate and drops), counted from the moment its completion was
        detected; the time since then (the plan's own analysis) is already spent."""
        secs = follow_task.parse_after(after)
        rec = self.apply_deadline(ir, follow_task.deadline_text(secs, float(follow_rec["detected_epoch"]), now=now), now=now)
        rec["deadline"] = f"{after} after the recording ended"
        rec["relative_to"] = {"event": "recording_complete", "detected_at": follow_rec["detected_at"], "after_seconds": secs, "reason": follow_rec.get("reason")}
        ir.doc["deadline"] = rec
        return rec

    def _progress_tracker(self, ir: ProjectIR, ops: List[Any], job: Any) -> Any:
        """ADR-140: the render's progress, weighted by this machine's speed-book estimates; each snapshot is written to <job>/progress.json, to
        stderr as one JSON line when VIDEO_AGENT_PROGRESS=jsonl (what the MCP server reads), and to `on_progress`."""
        from .execution.progress import Progress
        try:
            book = deadline_task.SpeedBook(self.workspace)
            rows = deadline_task.estimate(ops, deadline_task.media_seconds(ir.doc), book, deadline_task.machine_key(self._hw_encoder()))
            est = {r["op_id"]: float(r["seconds"]) for r in rows}
        except (OSError, ValueError, KeyError, TypeError):
            est = {}
        stream = os.environ.get("VIDEO_AGENT_PROGRESS", "").strip().lower() == "jsonl"

        def sink(snap: Dict[str, Any]) -> None:
            try:
                _write_json(job.dir / "progress.json", snap)
            except OSError:
                pass
            if stream:
                sys.stderr.write(json.dumps({"video_agent_progress": snap}, ensure_ascii=False) + "\n")
                sys.stderr.flush()
            for cb in self.on_progress:
                cb(snap)
        return Progress(ops, est, sink, job_id=job.id)

    def status(self, job_ref: str = "last") -> Dict[str, Any]:
        """ADR-140 (`video-agent status --json`): a job's state, its last progress snapshot and, when it failed or was blocked, the error with its
        class. `job_ref` is a job id or `last`."""
        store = JobStore(self.workspace)
        job = store.latest() if job_ref == "last" else store.load(job_ref)
        if job is None:
            raise FileNotFoundError(f"no job in {self.workspace}")
        doc: Dict[str, Any] = {"job": job.id, "state": job.state, "updated_at": job.updated_at, "ir_path": job.ir_path, "plan_version": job.plan_version}
        for name, key in (("progress.json", "progress"), ("chunks.json", "chunks")):
            p = job.dir / name
            if p.is_file():
                try:
                    doc[key] = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    doc[key] = None
        err_ = job.dir / "error.json"
        if err_.is_file():
            try:
                doc["error"] = json.loads(err_.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        if "error" not in doc and job.state in ("BLOCKED", "FAILED") and job.history:
            reason = job.history[-1].get("reason") or ""
            cls = "policy" if "production plan is" in reason or "REJECTED" in reason else ("environment" if "DISK" in reason else "input")
            doc["error"] = {"error_class": cls, "reason": reason, "code": None, "retry_helps": False}
        return doc

    def _hw_encoder(self) -> bool:
        try:
            return self.caps.resolve().get("gpu") is not None and self.caps.resolve()["gpu"].status == "AVAILABLE"
        except Exception:   # a capability probe that cannot run says nothing about the encoder
            return False

    def apply_deadline(self, ir: ProjectIR, deadline: str, now: Optional[float] = None) -> Dict[str, Any]:
        """ADR-133 (deadline mode, roadmap step 22): estimate the plan's compiled steps from this machine's speed book, drop the optional
        finishing that would miss the deadline, and record `deadline` in the IR (status fits | at_risk)."""
        import tempfile as _tempfile

        def ops_of(ir_: ProjectIR):
            with _tempfile.TemporaryDirectory(prefix="video-agent-deadline-") as d:
                return compile_ir(ir_, d)[0]
        rec = deadline_task.apply(ir, deadline, ops_of, self.workspace, self._hw_encoder(), now=now)
        if rec.get("warning"):
            ir.doc["analysis"].setdefault("warnings", []).append("deadline: " + rec["warning"])
        return rec

    def preflight(self, ir: ProjectIR, free_fn: Optional[Any] = None) -> Dict[str, Any]:
        """ADR-126: a fast check of the plan's deliverables before any encode; every problem at once. Nothing is encoded or run."""
        from .execution import preflight as pf
        from .tools.publish.adapter import pinned_contract as publish_contract
        free_fn = free_fn or pf.disk_free
        router = self.adapter(ir.doc["execution"].get("allowed_inputs") or [])
        tooling = self._preflight_tooling(ir, router)
        if ir.doc["project"].get("kind") == blank_task.PROJECT_KIND:   # ADR-151: the files the clip names, the workspace's room
            return pf.run_blank(ir.doc, ir.doc["execution"]["blank"], tooling, free_fn=free_fn)
        if ir.doc["project"].get("kind") == offload_task.PROJECT_KIND:
            step = next((st for st in ir.doc["plan"]["steps"] if st["skill"] == offload_task.SKILL), {})
            plan_obs = next((o["data"] for o in ir.doc["analysis"]["observations"] if o["kind"] == offload_task.PLAN_OBS_KIND), {})
            return pf.run_offload(ir.doc, step, plan_obs, tooling, free_fn=free_fn)
        job_dir = str(Path(self.workspace) / "jobs" / "<job_id>")
        try:
            ops, paths, err = (*compile_ir(ir, job_dir), None)
        except (CompileError, KeyError, ValueError) as exc:
            ops, paths, err = [], {}, str(exc)
        try:
            rules = load_profile(((ir.doc["project"].get("profile") or {}).get("name")) or "generic").rules
        except (FileNotFoundError, ValueError):
            rules = []
        presets = platforms = None
        export_tool = next((st.get("tool") for st in ir.doc["plan"]["steps"] if st["skill"] == "delivery_export" and st.get("tool")), None)
        skill = getattr(router.adapter_for(export_tool), "skill", None) if export_tool else None   # the engine whose contract names the presets
        if skill is not None and hasattr(skill, "catalog_check"):
            try:
                chk = skill.catalog_check()
                presets, platforms = chk.presets, chk.platforms
            except Exception:  # noqa: BLE001 -- an unreadable contract leaves the preset / platform unverified, never refused
                pass
        return pf.run(ir.doc, ops=ops, paths=paths, job_dir=job_dir, subjects=delivery_subjects(ir.doc), profile_rules=rules, presets=presets, platforms=platforms,
                      upload_limits=publish_contract().get("upload_limits") or {}, tooling=tooling, free_fn=free_fn, compile_error=err)

    def render(self, ir: ProjectIR, ir_path: str, approve: Optional[List[str]] = None, timeout: Optional[float] = None, who: Optional[str] = None,
               resume: Optional[str] = None, skip_preflight: bool = False) -> Dict[str, Any]:
        """One job (`_render_job`). Every child process the job starts -- each Skill and engine, QA and the checks after it -- gets the
        job's own private temporary directory as TMPDIR / TEMP / TMP, removed when the job ends however it ends (ADR-127)."""
        with job_temp_dir():
            out = self._render_job(ir, ir_path, approve=approve, timeout=timeout, who=who, resume=resume, skip_preflight=skip_preflight)
        if out.get("error") and (out.get("job") or {}).get("id"):   # ADR-140: what `status` reports for this job
            try:
                _write_json(Path(self.workspace) / "jobs" / out["job"]["id"] / "error.json", out["error"])
            except OSError:
                pass
        if ir is not None and (ir.doc.get("delivery") or {}).get("shorts") and out.get("status") in ("COMPLETED", "REVIEW"):
            out["shorts"] = self.render_shorts(load_ir(ir_path), ir_path, timeout=timeout, who=who)   # ADR-138: each confirmed clip, a project of its own
        return out

    def render_shorts(self, ir: ProjectIR, ir_path: str, timeout: Optional[float] = None, who: Optional[str] = None) -> Dict[str, Any]:
        """ADR-138: every APPROVED `shorts.clip` of the plan, planned and rendered as its own project: the clip's trim, the vertical frame, captions
        burned in, the hook card, the platform's preset (and the upload's dry run when asked). The person's yes to the clip is the approval of what
        the clip decision lists, so the clip's project is rendered with its decisions approved by that yes (recorded as such). A clip waiting for
        approval, rejected or failed is listed with why; nothing is guessed."""
        rec = ir.doc["delivery"]["shorts"]
        who = who or _default_who()
        decs = {d["id"]: d for d in ir.doc["decisions"]}
        asset = ir.doc["assets"][rec["asset"]]
        tr = next((o for o in ir.doc["analysis"]["observations"] if o.get("kind") == "transcript" and o.get("asset_id") == rec["asset"]), None)
        language = ((tr or {}).get("parameters") or {}).get("language")
        stem = Path(ir_path).name.split(".")[0]
        base = Path(self.workspace) / "shorts" / stem
        base.mkdir(parents=True, exist_ok=True)
        profile_path = base / f"profile-{rec['platform']}.json"
        prof = {"name": f"shorts-{rec['platform']}", "version": "1", "extends": ir.doc["project"]["profile"]["name"],
                "description": f"ADR-138: one vertical {rec['platform']} clip of a shorts set", "delivery": shorts_task.child_profile({}, rec["platform"])["delivery"]}
        profile_path.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
        items: List[Dict[str, Any]] = []
        for c in rec["clips"]:
            d = decs.get((c.get("decision_ids") or [None])[0]) or {}
            row: Dict[str, Any] = {"index": c["index"], "start": c["start"], "end": c["end"], "hook": c["hook"], "quote": c["quote"], "decision_id": d.get("id")}
            if d.get("status") != "APPROVED":
                row.update(status="WAITING_FOR_APPROVAL" if d.get("status") == "PROPOSED" else str(d.get("status") or "MISSING"),
                           reason="the clip is rendered only after a person approves its shorts.clip decision")
                items.append(row)
                continue
            # one child per parent project, plan version and clip (two parents with the same file stem, or a revised parent, never share one)
            child_path = str(Path(self.workspace) / "plans" / "shorts" / ir.doc["project"]["id"] / f"v{ir.version}" / f"{stem}.short{c['index']:02d}.project.json")
            try:
                existing = load_ir(child_path) if os.path.isfile(child_path) else None
                if existing is not None and ((existing.doc.get("provenance") or {}).get("shorts_parent") or {}).get("decision_id") == d["id"]:
                    child = existing   # rendered before for this approved clip: the same plan again, so its artifacts keep their provenance
                else:
                    # the parent's recorded preferences (never the stores' newer rules), minus the subtitle mode the clip sets itself
                    prefs = ((ir.doc.get("request") or {}).get("args") or {}).get("preferences") or {}
                    replay = {k: (prefs.get("values") or {})[k] for k in prefs.get("applied") or [] if k in (prefs.get("values") or {})
                              and not k.startswith(("subtitle.mode", "subtitle.burn_in", "edit.trim", "edit.fill", "motion.hook", "publish."))}
                    child = self.plan([asset["path"]], str(profile_path.with_suffix("")), user_requirements={**replay, **shorts_task.child_requirements(c, rec)},
                                      project_name=f"{stem}-short{c['index']:02d}", params={"language": language} if language else None, use_preferences=False)
                    child.doc["provenance"]["shorts_parent"] = {"project": ir.doc["project"]["id"], "plan_version": ir.version, "clip": c["index"], "decision_id": d["id"],
                                                                "approved_by": ((ir.doc["execution"].get("approvals") or {}).get(d["id"]) or {}).get("by")}
                    save_ir(child, child_path)
                res = self.render(load_ir(child_path), child_path, approve=["all"], timeout=timeout, who=f"{who} (shorts clip {c['index']}, {d['id']})")
            except (ValueError, OSError) as e:
                row.update(status="FAILED", reason=str(e)[:500])
                items.append(row)
                continue
            arts = [a for a in res.get("artifacts") or [] if str(a.get("logical_name", "")).endswith(f"_delivery_{rec['platform']}")]
            row.update(status=res.get("status"), project=child_path, job=(res.get("job") or {}).get("id"), artifact=arts[0]["path"] if arts else None,
                       **({"publish": res["publish"]} if res.get("publish") else {}))
            items.append(row)
        done = sum(1 for r in items if r["status"] in ("COMPLETED", "REVIEW"))
        return {"rule": shorts_task.RULE_VERSION, "platform": rec["platform"], "clips": items, "rendered": done, "of": len(items)}

    def _render_job(self, ir: ProjectIR, ir_path: str, approve: Optional[List[str]] = None, timeout: Optional[float] = None, who: Optional[str] = None,
                    resume: Optional[str] = None, skip_preflight: bool = False) -> Dict[str, Any]:
        """resume: a previous job id (or "last") whose completed operations may be reused. The new job stays a new job;
        reuse is decided per operation by the chained idempotency key and by the recorded output still being intact."""
        who = who or _default_who()
        store = JobStore(self.workspace)
        prior: Optional[Job] = None
        resume_note: Optional[Dict[str, Any]] = None
        render_reuse = None
        if not resume:   # ADR-182: a revision back to a rendered version reuses that render's operations
            hist = ((ir.doc.get("revision") or {}).get("history") or [])
            rr = (hist[-1].get("render_reuse") if hist and hist[-1].get("version") == ir.version else None) or None
            if rr and rr.get("content_hash") == relative_task.content_hash(ir.doc) and (Path(self.workspace) / "jobs" / str(rr.get("job_id")) / "job.json").is_file():
                render_reuse, resume = dict(rr), str(rr["job_id"])
        if resume:
            prior = store.latest(ir_path) if resume == "last" else store.load(resume)
            if prior is None:
                raise FileNotFoundError(f"no previous job to resume for {ir_path}")
            resume_note = {"resumed_from": prior.id, "prior_state": prior.state, "prior_plan_hash": prior.plan_hash, "plan_hash": ir.plan_hash(),
                           "plan_changed": bool(prior.plan_hash) and prior.plan_hash != ir.plan_hash(), "candidate_ops": len(prior.completed_ops),
                           **({"render_reuse": render_reuse} if render_reuse else {})}
        job = store.create()
        job.ir_path = ir_path
        job.plan_hash = ir.plan_hash()
        job.plan_version = ir.version
        if prior is not None:
            job.resumed_from = prior.id
            job.completed_ops = dict(prior.completed_ops)
            ir.doc["execution"]["resume_from"] = prior.id
        job.transition("INGESTING", "render requested")
        job.transition("ANALYZING")
        job.transition("PLANNING")
        if ir.rejected_cited():
            reasons = {d["id"]: (ir.doc["execution"].get("reviews") or {}).get(d["id"], {}).get("reason") for d in ir.rejected()}
            job.transition("BLOCKED", "plan cites REJECTED decisions; revise before rendering")
            store.save(job)
            return {"job": job.to_dict(), "status": "BLOCKED", "rejected": reasons, "approved": [], "hint": "run `video-agent revise <project>`",
                    "error": _plan_error("policy", "REJECTED_CITED", "the plan cites rejected decisions: revise it")}
        rep = self.validate(ir)
        if not rep.ok:
            job.transition("FAILED", "validation failed")
            store.save(job)
            return {"job": job.to_dict(), "validation": rep.to_dict(), "status": "FAILED",
                    "error": _plan_error("input", "VALIDATION_FAILED", "; ".join(rep.errors[:3]))}
        if approve:
            approved = ir.approve(approve, who)
        else:
            approved = []
        if ir.blocked():
            job.transition("BLOCKED", "; ".join(d["reason"] for d in ir.blocked()))
            store.save(job)
            return {"job": job.to_dict(), "status": "BLOCKED", "blocked": ir.blocked(), "approved": approved,
                    "error": _plan_error("policy", "PLAN_BLOCKED", "; ".join(d["reason"] for d in ir.blocked())[:500])}
        pending = ir.pending_confirmations()
        if not pending and ir.needs_reapproval():
            job.transition("WAITING_FOR_APPROVAL", f"plan v{ir.version} has not been approved")
            store.save(job)
            save_ir(ir, ir_path)
            return {"job": job.to_dict(), "status": "WAITING_FOR_APPROVAL", "pending": [], "approved": approved, "plan_version": ir.version,
                    "hint": f"plan v{ir.version} is a revision: approve it with `video-agent approve <project> --decision all` (or render --approve all)"}
        if pending:
            job.transition("WAITING_FOR_APPROVAL", f"{len(pending)} decision(s) need confirmation")
            store.save(job)
            save_ir(ir, ir_path)
            return {"job": job.to_dict(), "status": "WAITING_FOR_APPROVAL", "pending": pending, "approved": approved,
                    "hint": "re-run with --approve <id,...> or --approve all"}
        st = ir.refresh_plan_status()   # the ProductionPlan status is the review state; only APPROVED reaches the compiler
        if st != "APPROVED":
            job.transition("BLOCKED" if st in ("REJECTED", "BLOCKED") else "WAITING_FOR_APPROVAL", f"production plan is {st}")
            store.save(job)
            return {"job": job.to_dict(), "status": "BLOCKED" if st in ("REJECTED", "BLOCKED") else "WAITING_FOR_APPROVAL", "plan_status": st, "approved": approved}
        # ADR-126: the export preflight, after the approval and before any encode; its errors refuse the render unless skipped, and a skip is recorded
        preflight = {"skipped": True} if skip_preflight else self.preflight(ir)
        job.dir.mkdir(parents=True, exist_ok=True)
        (job.dir / "preflight.json").write_text(json.dumps(preflight, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        ir.doc["execution"]["preflight"] = {"job_id": job.id, "at": now_iso(), "skipped": bool(skip_preflight), "who": who,
                                            **({} if skip_preflight else {"ok": preflight["ok"], "errors": [p["code"] for p in preflight["problems"] if p["severity"] == "error"],
                                                                          "warnings": [p["code"] for p in preflight["problems"] if p["severity"] == "warning"]})}
        if not skip_preflight and not preflight["ok"]:
            errs = [p for p in preflight["problems"] if p["severity"] == "error"]
            job.transition("BLOCKED", "preflight: " + "; ".join(f"{p['code']} {p['field']}" for p in errs))
            store.save(job)
            save_ir(ir, ir_path)
            env_codes = {"DISK_SPACE_LOW", "OUTPUT_DIR_NOT_WRITABLE", "TOOL_MISSING", "FONT_MISSING"}
            return {"job": job.to_dict(), "status": "BLOCKED", "preflight": preflight, "approved": approved,
                    "error": _plan_error("environment" if all(p["code"] in env_codes for p in errs) else "input", errs[0]["code"], errs[0]["message"]),
                    "hint": "fix the preflight errors (video-agent preflight <project>), or render with --skip-preflight to run anyway (recorded in the run)"}
        if ir.doc["project"].get("kind") == offload_task.PROJECT_KIND:   # ADR-066: the approved card offload, not a compiled media pipeline
            return self._execute_offload(ir, ir_path, job, store, approved, who, timeout)
        if ir.doc["project"].get("kind") == blank_task.PROJECT_KIND:   # ADR-151: the approved clip with no source media, not a compiled media pipeline
            return self._execute_blank(ir, ir_path, job, store, approved, who, timeout)
        job.transition("EXECUTING")
        store.save(job)
        if (ir.doc.get("delivery") or {}).get("nle"):   # ADR-089: nle-bridge reads the project IR this job executes, as a file of the job
            save_ir(ir, str(job.dir / "nle" / "project.json"))
        ops, paths = compile_ir(ir, str(job.dir))
        adapter = self.adapter(ir.doc["execution"].get("allowed_inputs") or [])
        ex = Executor(adapter, max_attempts=int(ir.doc["execution"]["recovery_policy"]["max_attempts"]), timeout=timeout, completed_keys=job.completed_ops)
        chunked = ir.doc.get("chunked_render")
        op_states: Dict[str, str] = {}

        def checkpoint(op: Any, state: str) -> None:
            """ADR-135: after every operation, the job records what is done (a killed render resumes from here) and, for a chunked
            render, the chunk state (`<job>/chunks.json`)."""
            op_states[op.id] = state
            job.completed_ops = dict(ex.completed)
            store.save(job)
            if chunked:
                _write_json(job.dir / "chunks.json", chunks_task.progress(chunked, ops, op_states))
        ex.checkpoint = checkpoint
        tracker = self._progress_tracker(ir, ops, job)   # ADR-140: step, percent, ETA, chunk -- in <job>/progress.json, `status`, and MCP progress
        ex.progress = tracker
        try:
            result = ex.run(ops, paths)
        finally:
            job.completed_ops = ex.completed
            store.save(job)  # whatever happens next, the job file reflects the operations that completed
            if chunked:
                _write_json(job.dir / "chunks.json", chunks_task.progress(chunked, ops, op_states))
        try:   # ADR-133: how fast each tool ran here, for the next plan with a deadline (never fails the render)
            deadline_task.record_run(self.workspace, self._hw_encoder(), ir.doc, ops, result.results, result.skipped)
        except OSError:
            pass
        out: Dict[str, Any] = {"job": None, "status": result.status, "execution": result.to_dict(), "approved": approved, "paths": paths, "resume": resume_note, "preflight": preflight}
        out["progress"] = tracker.final(result.status)
        if result.status != "COMPLETED" and result.recovery:   # ADR-140: what to fix and whether a retry helps, with the tool's own code
            last = result.recovery[-1]
            out["error"] = {k: last.get(k) for k in ("error_class", "code", "recovery_class", "retry_helps", "fix", "tool", "op", "reason")}
        if chunked:
            out["chunks"] = chunks_task.progress(chunked, ops, op_states)
        if result.status != "COMPLETED":
            job.transition(result.status if result.status in ("FAILED", "BLOCKED", "CANCELLED") else "FAILED", f"op {result.failed_op}")
        else:
            job.transition("QA")
            checks = {op.args["input"]: r for op in ops if op.skill == "delivery_check" for r in result.results if r.op_id == op.id}
            exports = {op.outputs[0]: r for op in ops if op.skill == "delivery_export" and op.outputs for r in result.results if r.op_id == op.id}   # ADR-121
            qc_results = {op.args["input"]: r for op in ops if op.skill == "qc_check" and op.args.get("input") for r in result.results if r.op_id == op.id}   # the QC gate's reports, per artifact (ADR-032)
            qc_packages = [(op.args, next((r for r in result.results if r.op_id == op.id), None)) for op in ops if op.skill == "qc_check" and op.args.get("artifacts")]   # ADR-065
            qa_reqs = ((ir.doc.get("request") or {}).get("args") or {}).get("requirements")
            qa_tools = self.tools_for(adapter, qa_reqs)
            self.require_tools(qa_tools, ["media_probe", "loudness_analysis", "delivery_check"], adapter, qa_reqs)
            documents = {op.args["input"]: next((r for r in result.results if r.op_id == op.id), None) for op in ops if op.skill == DOCUMENT_SKILL}   # ADR-095
            qa = run_qa(adapter, ir.doc, paths, result.results, sheet_dir=str(job.dir / "qa"), check_by_artifact=checks, tools=qa_tools, qc_by_artifact=qc_results, qc_packages=qc_packages,
                        documents=documents, export_by_artifact=exports)
            out["qa"] = qa.to_dict()
            try:
                artifacts = self._register_artifacts(ir, ir_path, job, ops, paths, qa)
            except ArtifactError as e:
                job.transition("FAILED", f"artifact registration failed: {e}")
                store.save(job)
                out.update({"job": job.to_dict(), "status": "FAILED", "artifact_error": {"kind": e.kind, "message": str(e)}})
                return out
            job.artifacts = [a.to_dict() for a in artifacts]
            out["artifacts"] = job.artifacts
            if ((ir.doc.get("qa") or {}).get("transcript_verify") or {}).get("enabled"):
                # ADR-110: re-transcribe the deliverables and list where to listen; never a QA status, a stage or an edit
                out["qa"]["transcript_verification"] = self._verify_transcripts(ir, adapter, paths, qa_reqs)
            te = self._retime_transcript_edits(ir, adapter, job)   # ADR-123: the transcript / subtitles on the cut timeline
            if te is not None:
                out["transcript_edit"] = te
            if (ir.doc.get("delivery") or {}).get("publish"):   # ADR-087: the offline plan + dry run of the approved upload; nothing is uploaded here
                out["publish"] = self._publish_prepare(ir, adapter, job, job.artifacts)
            job.transition("COMPLETED" if qa.status != "FAIL" else "REVIEW", f"qa {qa.status}")
            if qa.status == "FAIL":
                out["status"] = "REVIEW"
        prov = build_provenance(ir.doc, ops, result.results, paths, result.recovery, out.get("qa", {}), who=who)
        prov["skill_observations"] = self._skill_observations(ops, result.results)
        prov["resume"] = resume_note
        prov["skipped"] = result.skipped
        tvr = (out.get("qa") or {}).get("transcript_verification")
        if tvr is not None:   # ADR-110: every re-transcription (or why there was none) is a provenance row
            prov["transcript_verification"] = {k: tvr.get(k) for k in ("rule", "status", "measurements", "warnings")}
        prov["reused"] = result.reused
        prov["preflight"] = dict(ir.doc["execution"].get("preflight") or {})   # ADR-126: what the preflight found, or that it was skipped
        prov["plan_version"] = ir.version
        prov["reviews"] = ir.doc["execution"].get("reviews", {})
        ir.doc["provenance"]["runs"].append({"job_id": job.id, "at": now_iso(), "status": out["status"], "who": who, "plan_hash": job.plan_hash, "plan_version": ir.version,
                                             "resumed_from": job.resumed_from, "skipped": result.skipped, "preflight": dict(ir.doc["execution"].get("preflight") or {}),
                                             **({"transcript_verification": {"status": tvr.get("status"), "counts": tvr.get("counts"), "warnings": tvr.get("warnings")}} if tvr is not None else {})})
        ir.doc["provenance"]["recovery"] = result.recovery
        save_ir(ir, ir_path)
        save_ir(ir, str(job.dir / "ir.json"))
        write_audit(str(job.dir / "provenance.json"), prov)
        # ProductionReceipt (docs/SPEC.md §6, ADR-040): emitted once execution reaches this point -- any terminal
        # Executor status, "the Plan finished running" per PROVENANCE.md §4, not that it fully passed. Never
        # reached for a Plan that was rejected/blocked/pending approval before execution started (this line is
        # after `ex.run()`, not before it) -- nothing ran yet, so there is nothing to record (I5, resolved).
        receipt_body = build_receipt(ir.doc, result.status, result.failed_op, out.get("artifacts") or [], (out.get("qa") or {}).get("items"),
                                     skill_observations=prov.get("skill_observations"))   # ADR-085: engine obligations (dubbing credits / watermark)
        receipt_path = str(job.dir / "receipt.json")
        Path(receipt_path).write_text(json.dumps(receipt_body, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        rst = self.artifact_store()
        chk = rst.integrity(receipt_path)
        receipt_artifact = rst.register(Artifact(path=receipt_path, type="PRODUCTION_RECEIPT", hash=chk["sha256"], size=chk["size"],
                                                 id=artifact_id(ir.doc["project"]["id"], ir.doc["plan"].get("id", ""), "production_receipt", chk["sha256"]),
                                                 logical_name="production_receipt", project_id=ir.doc["project"]["id"], plan_id=ir.doc["plan"].get("id", ""),
                                                 plan_version=ir.version, job_id=job.id, jobs=[job.id],
                                                 provenance={"ir_path": ir_path, "plan_hash": ir.doc["provenance"].get("plan_hash"), "ir_hash": ir.doc["provenance"].get("ir_hash"),
                                                             "provenance_path": str(job.dir / "provenance.json"), "receipt_body_id": receipt_body["id"]}))
        out["receipt"] = receipt_body
        out["receipt_artifact_id"] = receipt_artifact.id
        (job.dir / "report.json").write_text(json.dumps({k: v for k, v in out.items() if k != "job"}, indent=2, default=str) + "\n", encoding="utf-8")
        (job.dir / "report.md").write_text(render_report_md(ir.doc, out, job.id), encoding="utf-8")
        store.save(job)
        out["job"] = job.to_dict()
        out["report"] = str(job.dir / "report.md")
        return out

    # ---- post-render transcript check (ADR-110): a list of places for a person to listen to, never a verdict
    def _verify_transcripts(self, ir: ProjectIR, adapter: Any, paths: Dict[str, str], reqs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Each deliverable re-transcribed by the registry-selected `speech_transcription` tool (word timestamps; the plan's language /
        engine / model unless `verify.transcript.*` names others) and compared with the words the plan kept (agent/transcript_verify.py).
        A missing tool, a Skill failure or a deliverable that cannot be compared is a warning and a measurement row, never an exception."""
        doc = ir.doc
        cfg = dict((doc.get("qa") or {}).get("transcript_verify") or {})
        res: Dict[str, Any] = {"rule": verify_task.RULE_VERSION, "config": cfg, "status": "NOT_RUN", "deliverables": [], "warnings": [], "measurements": [],
                               "counts": {k: 0 for k in verify_task.KINDS},
                               "note": "a list of places to listen to; it never fails the job, changes a QA status or edits anything: the judgement is a person's"}
        tool = self.tools_for(adapter, reqs).get(verify_task.SKILL)
        if not tool:
            res["warnings"].append(f"{verify_task.KEY}: no tool for {verify_task.SKILL} here (transcription-skill is not installed or not usable), so the delivered files were not re-transcribed")
            res["measurements"].append({"skill": verify_task.SKILL, "tool": None, "ok": False, "reason": "no tool selected"})
            return res
        obs = (doc.get("analysis") or {}).get("observations") or []
        skill = adapter.adapter_for(tool) if hasattr(adapter, "adapter_for") else None
        failed = 0
        for subject in delivery_subjects(doc):
            src_tr = next((o for o in obs if o.get("kind") == "transcript" and o.get("asset_id") in subject["sources"]), None)
            src_params = (src_tr or {}).get("parameters") or {}
            params: Dict[str, Any] = {"word_timestamps": True}
            for k in ("language", "engine", "model"):
                v = cfg.get(k) or (((src_tr or {}).get("data") or {}).get("language") if k == "language" else src_params.get(k))
                if v:
                    params[k] = v
            if src_params.get("word_segmentation") == transcribe_task.DICTIONARY and params.get("language") == transcribe_task.DICTIONARY_LANGUAGE:
                params["word_segmentation"] = transcribe_task.DICTIONARY   # ADR-113: the delivered words segmented as the planned words were
            unsegmented = None   # ADR-187: a Skill without dictionary segmentation would return other words than the planned ones (unit char does not depend on it)
            if "word_segmentation" in params and cfg.get("unit", "word") == "word" and isinstance(skill, TranscriptionAdapter):
                try:
                    transcribe_task.check_contract_declares({"word_segmentation": params["word_segmentation"]}, skill.contract, tool)
                except ValueError as e:
                    unsegmented = str(e)
            for t in doc["delivery"]["targets"]:
                logical = f"{subject['id']}_delivery_{t['id']}"
                if logical not in paths:
                    continue
                if unsegmented:
                    why = f"the plan's words are dictionary words and the delivered file's cannot be: {unsegmented}"
                    res["warnings"].append(f"{logical}: not compared: {why}")
                    res["measurements"].append({"skill": verify_task.SKILL, "tool": tool, "subject": subject["id"], "artifact": logical, "ok": False, "reason": why})
                    res["deliverables"].append({**verify_task.not_compared(subject, cfg, why), "artifact": logical})
                    continue
                budget = {"timeout": round(max(600.0, 3.0 * float(subject.get("duration") or 0.0)), 1)}   # long files: three times real time, at least 10 minutes
                r = adapter.measure(tool, {"input": paths[logical], "asset_id": logical[:120], "parameters": params, "budget": budget})
                data = r.data if isinstance(r.data, dict) else {}
                row = {"skill": verify_task.SKILL, "tool": tool, "subject": subject["id"], "artifact": logical, "ok": bool(r.ok and data.get("transcript")), "seconds": r.seconds,
                       "parameters": params, "engine": data.get("engine"), "cache": data.get("cache")}
                if not row["ok"]:
                    err = data.get("error") or {}
                    row["error"] = {"code": err.get("code"), "message": str(err.get("message") or "")[:300]}
                    if err.get("hint"):   # a guided refusal (ADR-107 addendum 7: the model's language limit): what would work, in the row and the warning
                        row["error"].update(recovery_class=err.get("recovery_class"), hint=str(err["hint"])[:600])
                    res["measurements"].append(row)
                    res["warnings"].append(f"{logical}: re-transcription failed ({err.get('code')}: {str(err.get('message') or '')[:200]}); not compared"
                                           + (f" -- {str(err['hint'])[:400]}" if err.get("hint") else ""))
                    failed += 1
                    continue
                res["measurements"].append(row)
                rep = verify_task.verify_deliverable(doc, subject, data["transcript"], cfg)
                rep["artifact"] = logical
                res["deliverables"].append(rep)
                for k in verify_task.KINDS:
                    res["counts"][k] += int((rep.get("counts") or {}).get(k, 0))
        statuses = {d["status"] for d in res["deliverables"]}
        if res["deliverables"]:
            res["status"] = "CHECK_HERE" if "CHECK_HERE" in statuses else ("NOT_COMPARED" if statuses == {"NOT_COMPARED"} else "CLEAN")
            if failed:
                res["status"] += "_PARTIAL"
        return res

    # ---- feedback scopes and the preference store (ADR-111): promotion is an explicit, recorded step; stores are versioned
    def promote_feedback(self, ir: ProjectIR, ir_path: str, feedback_id: str, who: Optional[str] = None, confirm_scope: Optional[str] = None,
                         reason: str = "") -> Dict[str, Any]:
        """One feedback item of this project → a new version of the channel's store (scope channel) or the global one (all_videos). Only its
        structured --set keys become rules; a candidate scope (proposed by an AI) needs `confirm_scope` naming that scope; this_video items
        and items promoted before are refused. The item records the store, version, who and when."""
        who = who or _default_who()
        fb = next((f for f in ir.doc["revision"]["feedback"] if f.get("id") == feedback_id), None)
        if fb is None:
            raise prefs_task.PreferenceError(f"no feedback {feedback_id!r} in this project (ids: {', '.join(f['id'] for f in ir.doc['revision']['feedback']) or 'none'})")
        if fb.get("promotion"):
            raise prefs_task.PreferenceError(f"feedback {feedback_id} was promoted already ({fb['promotion']['store']} v{fb['promotion']['version']})")
        scope = fb.get("scope") or prefs_task.DEFAULT_SCOPE
        if fb.get("scope_status") == "candidate":
            if confirm_scope is None or prefs_task.check_scope(confirm_scope) != fb.get("proposed_scope"):
                raise prefs_task.PreferenceError(f"feedback {feedback_id}'s scope {fb.get('proposed_scope')!r} was proposed by an AI: confirm it with --confirm-scope {fb.get('proposed_scope')}")
            scope = fb["proposed_scope"]
        elif confirm_scope is not None and prefs_task.check_scope(confirm_scope) != scope:
            raise prefs_task.PreferenceError(f"feedback {feedback_id} has scope {scope!r}, not {confirm_scope!r}: a scope is not changed at promotion")
        if scope == "this_video":
            raise prefs_task.PreferenceError(f"feedback {feedback_id} is for this video only (scope this_video): it is not promoted")
        values = dict(fb.get("structured") or {})
        if not values:
            raise prefs_task.PreferenceError(f"feedback {feedback_id} has no --set keys: free text has no rule to store (it stays in this project's feedback)")
        bad = sorted(k for k in values if k not in BRIEF_REQUIREMENT_KEYS)
        if bad:
            raise prefs_task.PreferenceError(f"key(s) {', '.join(bad)} cannot be a stored preference (file paths, jobs, providers and approval policies stay per project)")
        _check_requirement_keys(values)
        channel = ir.doc["project"].get("channel_id")
        if scope == "channel" and not channel:
            raise prefs_task.PreferenceError("scope channel needs the project's channel (revise with --channel <name>)")
        store = prefs_task.PreferenceStore(self.workspace, channel if scope == "channel" else None)
        v = store.promote(values, who, reason or f"feedback {feedback_id} of {ir.doc['project']['name']} v{fb['plan_version']}",
                          {"project_id": ir.doc["project"]["id"], "feedback_id": feedback_id, "plan_version": fb["plan_version"], "scope": scope})
        if fb.get("scope_status") == "candidate":
            fb.update(scope=scope, scope_status="confirmed", confirmed_by=who, confirmed_at=v["at"])
        fb["promotion"] = {"store": store.name, "version": v["version"], "by": who, "at": v["at"]}
        save_ir(ir, ir_path)
        return {"feedback_id": feedback_id, "scope": scope, "store": store.name, "version": v["version"], "previous": v["previous"], "rules": sorted(v["rules"]),
                "path": str(store.path), "note": "the next plan of this channel uses it; recorded plans keep the versions they used"}

    def preference_history(self, channel: Optional[str] = None) -> Dict[str, Any]:
        st = prefs_task.PreferenceStore(self.workspace, channel)
        d = st.doc()
        return {"store": st.name, "path": str(st.path), "current": d["current"], "versions": st.history()}

    def preference_show(self, channel: Optional[str] = None, version: Optional[int] = None) -> Dict[str, Any]:
        st = prefs_task.PreferenceStore(self.workspace, channel)
        return {"store": st.name, **st.version(version)}

    def preference_diff(self, channel: Optional[str], a: int, b: int) -> Dict[str, Any]:
        return prefs_task.PreferenceStore(self.workspace, channel).diff(a, b)

    def preference_rollback(self, channel: Optional[str], to: int, who: Optional[str] = None, reason: str = "") -> Dict[str, Any]:
        st = prefs_task.PreferenceStore(self.workspace, channel)
        v = st.rollback(to, who or _default_who(), reason)
        return {"store": st.name, "version": v["version"], "rolled_back_to": int(to), "previous": v["previous"], "rules": sorted(v["rules"]), "path": str(st.path)}

    def _log_corrections(self, ir: ProjectIR, ir_path: str) -> None:
        """ADR-111: keep the channel's corrections log current after feedback (a report; a log that cannot be written never fails a revision)."""
        if ir.doc["project"].get("channel_id"):
            try:
                self.corrections(ir, ir_path)
            except (OSError, ValueError):
                pass

    def corrections(self, ir: ProjectIR, ir_path: str) -> Dict[str, Any]:
        """Corrections per minute (ADR-111): feedback items given on each plan version ÷ that version's delivered minutes (the planned
        deliverable durations), the change from the previous version and the channel's recent average. A report: nothing acts on it."""
        docs: Dict[int, Dict[str, Any]] = {}
        for h in ir.doc["revision"].get("history") or []:
            snap = h.get("snapshot")
            if snap and Path(snap).is_file():
                try:
                    docs[int(h["from_version"])] = json.loads(Path(snap).read_text(encoding="utf-8"))
                except (OSError, ValueError, KeyError):
                    pass
        docs[ir.version] = ir.doc
        rows: List[Dict[str, Any]] = []
        for v in sorted(docs):
            minutes = round(sum(float(sj.get("duration") or 0.0) for sj in delivery_subjects(docs[v])) / 60.0, 4)
            n = sum(1 for f in ir.doc["revision"]["feedback"] if int(f.get("plan_version") or 0) == v)
            rows.append({"plan_version": v, "feedback": n, "delivered_minutes": minutes, "cpm": round(n / minutes, 3) if minutes > 0 else None})
        for prev, row in zip(rows, rows[1:]):
            row["change_from_previous"] = round(row["cpm"] - prev["cpm"], 3) if row["cpm"] is not None and prev["cpm"] is not None else None
        out: Dict[str, Any] = {"project_id": ir.doc["project"]["id"], "versions": rows, "channel": ir.doc["project"].get("channel_id"),
                               "note": "corrections per minute = feedback items given on a version / its delivered minutes; a report, nothing acts on it"}
        if out["channel"]:
            log = prefs_task.record_corrections(self.workspace, out["channel"], ir.doc["project"]["id"], ir.doc["project"]["name"], rows)
            out["channel_recent_average"] = prefs_task.recent_average(log, ir.doc["project"]["id"])
            if out["channel_recent_average"] and rows and rows[-1]["cpm"] is not None:
                out["change_from_channel_average"] = round(rows[-1]["cpm"] - out["channel_recent_average"]["cpm"], 3)
        return out

    # ---- publishing (ADR-087): render prepares, a human confirms
    def _publish_prepare(self, ir: ProjectIR, adapter: Any, job: Job, artifacts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """The approved `delivery.publish` of this plan, after QA / QC: the deliverable's artifact (it must have passed: stage candidate or
        approved), publish-skill's offline `plan` (PASS / WARN only) and the dry run of `upload` (its confirm_token for exactly these bytes,
        metadata and platform). Recorded in <job>/publish.json and returned; nothing is uploaded, no network is used."""
        pub = dict(ir.doc["delivery"]["publish"])
        rec: Dict[str, Any] = {"platform": pub["platform"], "target": pub["target"], "decision_ids": list(pub.get("decision_ids") or []), "uploaded": False, "attempts": []}

        def done(status: str, why: str = "", **extra: Any) -> Dict[str, Any]:
            rec.update(status=status, reason=why, **extra)
            (job.dir / "publish.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
            return rec
        decs = [ir.decision(x) for x in rec["decision_ids"]]
        if not decs or any(x is None or x["status"] != "APPROVED" for x in decs):
            return done("BLOCKED", "the publish decision is not approved")
        art = next((a for a in artifacts if a.get("logical_name") == pub["artifact"]), None)
        if art is None:
            return done("BLOCKED", f"no registered deliverable {pub['artifact']}")
        rec["artifact_id"] = art["id"]
        if art.get("stage") not in ("candidate", "approved") or art.get("qa_status") == "FAIL":
            return done("BLOCKED", f"the deliverable did not pass QA / QC (stage {art.get('stage')}, qa {art.get('qa_status')}, qc {(art.get('qa') or {}).get('qc')}); it is never published")
        publisher = adapter.adapter_for(PUBLISH_TOOL) if hasattr(adapter, "adapter_for") else None
        if publisher is None:
            return done("BLOCKED", "publish-skill is not installed (set VIDEO_AGENT_PUBLISH_DIR or install `publish`)")
        meta = {k: pub[k] for k in ("title", "description", "tags", "privacy") if pub.get(k) is not None}
        subj = pub["asset"]
        if pub.get("thumbnail"):
            th = next((a for a in artifacts if a.get("type") == "THUMBNAIL" and a.get("logical_name") == f"{subj}_thumbnail"), None)
            if th is None:
                return done("BLOCKED", "the plan's thumbnail was not produced")
            meta["thumbnail"] = th["path"]
        if pub.get("captions"):
            sc = next((a for a in artifacts if a.get("type") == "CAPTIONS" and a.get("logical_name") == f"{subj}_captions"), None)
            if sc is None:
                return done("BLOCKED", "the plan's subtitle sidecar was not produced")
            meta["captions"] = [{"path": sc["path"], "language": pub.get("caption_language")}]
        rec["metadata"] = {k: (v if k not in ("thumbnail", "captions") else (Path(v).name if k == "thumbnail" else [Path(c["path"]).name for c in v])) for k, v in meta.items()}
        plan = publisher.plan(art["path"], pub["platform"], meta)
        # publish-skill owns upload limits (its 0.2.0, ADR-107 addendum 18): the verdict is the Skill's. A row it marks `in_verdict: false`
        # (ffmpeg-skill check's duration / file size, `basis: guidance`) is recorded apart as guidance and is never a row to fix.
        named = [r for r in plan.get("checks") or [] if isinstance(r, dict) and r.get("status") != "PASS"]
        rec["plan"] = {"verdict": plan.get("verdict"), "error": plan.get("error"), "rows": [r for r in named if r.get("in_verdict") is not False],
                       "guidance": [r for r in named if r.get("in_verdict") is False]}
        if plan.get("error") or plan.get("verdict") not in PUBLISH_PLAN_OK:
            return done("BLOCKED", f"publish-skill plan: {plan.get('verdict') or (plan.get('error') or {}).get('code')}; fix the rows it names, re-render, nothing is uploaded")
        dry = publisher.dry_run(art["path"], pub["platform"], meta)
        if dry.get("error"):
            return done("BLOCKED", f"publish-skill dry run refused: {dry['error']['code']}: {dry['error']['message']}", dry_run={"error": dry["error"]})
        rec["dry_run"] = {"input": dry.get("input"), "metadata": dry.get("metadata"), "credentials": dry.get("credentials"), "platform": (dry.get("platform") or {}).get("id") or pub["platform"]}
        return done("AWAITING_CONFIRMATION", "publish-skill's plan and dry run passed; nothing was uploaded", confirm_token=dry["confirm_token"], sha256=art["hash"],
                    next=f"video-agent deliver {art['id']}, then (a human, once) video-agent publish {art['id']} --confirm {dry['confirm_token']}")

    def publish(self, art_id: str, confirm: str, who: Optional[str] = None) -> Dict[str, Any]:
        """ADR-087: the one upload of a delivered artifact, with the dry run's token a human typed. Refused unless the artifact is DELIVERED
        (stage final), its bytes are the ones the dry run hashed, its plan's publish decision is still APPROVED, and the token is the one render
        recorded; sent once and never retried by the agent (a new attempt only after a failure that published nothing, and only by a human
        running this again). The result is recorded in <job>/publish.json."""
        who = who or _default_who()
        st = self.artifact_store()
        a = st.get(art_id)
        if a is None:
            raise ArtifactError("ARTIFACT_MISSING", art_id)
        job = JobStore(self.workspace).load(a.job_id)
        path = job.dir / "publish.json" if job is not None else None
        if path is None or not path.exists():
            raise ValueError(f"no planned publish for {art_id}: render records one only for a plan with publish.platform")
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("artifact_id") == art_id and (rec.get("uploaded") or rec.get("status") == "UPLOADED"):
            raise ValueError(f"{art_id} is already uploaded to {rec.get('platform')}; the agent never uploads it twice and never retries")
        if rec.get("artifact_id") != art_id or rec.get("status") not in ("AWAITING_CONFIRMATION", "FAILED"):
            raise ValueError(f"publish of {art_id} is {rec.get('status')}: {rec.get('reason') or ''}".strip())
        if any(x.get("uploaded") or (x.get("error") or {}).get("code") not in SAFE_REATTEMPT for x in rec.get("attempts") or []):
            raise ValueError("an upload of this artifact was already attempted and may have published (or did): check the platform; the agent never retries it")
        if a.stage != "final":
            raise ValueError(f"artifact {art_id} is {a.stage}: deliver it first (video-agent deliver {art_id}), then publish")
        if not hmac.compare_digest(str(confirm or ""), str(rec.get("confirm_token") or "")):
            raise ValueError("the token is not the confirm_token of this artifact's dry run (render printed it); nothing was uploaded")
        chk = st.integrity(a.path)
        if not chk["ok"] or chk["sha256"] != rec.get("sha256"):
            raise ValueError("the deliverable changed since the dry run; re-render; nothing was uploaded")
        ir_path = (a.provenance or {}).get("ir_path")
        ir = load_ir(ir_path) if ir_path and os.path.exists(ir_path) else None
        pub = ((ir.doc.get("delivery") or {}).get("publish") if ir else None) or {}
        if not pub or ir.doc["plan"].get("id") != a.plan_id or any((ir.decision(x) or {}).get("status") != "APPROVED" for x in pub.get("decision_ids") or []) \
                or (pub.get("platform"), pub.get("target")) != (rec.get("platform"), rec.get("target")):
            raise ValueError("the plan's publish decision is no longer the approved one for this artifact; nothing was uploaded")
        publisher = self.adapter([str(Path(a.path).parent)]).adapter_for(PUBLISH_TOOL)
        if publisher is None:
            raise ValueError("publish-skill is not installed (set VIDEO_AGENT_PUBLISH_DIR or install `publish`)")
        meta = {k: pub[k] for k in ("title", "description", "tags", "privacy") if pub.get(k) is not None}
        arts = {x.logical_name: x for x in st.list(project_id=a.project_id, job_id=a.job_id)}
        if pub.get("thumbnail"):
            meta["thumbnail"] = arts[f"{pub['asset']}_thumbnail"].path
        if pub.get("captions"):
            meta["captions"] = [{"path": arts[f"{pub['asset']}_captions"].path, "language": pub.get("caption_language")}]
        res = publisher.upload(a.path, rec["platform"], meta, confirm)
        attempt = {"by": who, "at": now_iso(), "uploaded": bool(res.get("uploaded")) and not res.get("error"), "result": res.get("result"), "error": res.get("error"),
                   "seconds": res.get("seconds")}
        rec["attempts"].append(attempt)
        rec.update(uploaded=attempt["uploaded"], status="UPLOADED" if attempt["uploaded"] else "FAILED",
                   reason=("uploaded once by " + who) if attempt["uploaded"] else f"upload failed: {(attempt['error'] or {}).get('code')}")
        path.write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        return {"artifact_id": art_id, "platform": rec["platform"], "status": rec["status"], "uploaded": attempt["uploaded"], "result": attempt["result"], "error": attempt["error"],
                "retried": False, "note": "sent once; the agent never retries an upload"}

    @staticmethod
    def _skill_observations(ops, results) -> List[Dict[str, Any]]:
        """OBSERVED measurements an editing Skill reported for the outputs it delivered (ADR-028): agent Observation records in
        provenance, keyed by the operation and its output artifact id; never fed back into the IR's analysis."""
        out: List[Dict[str, Any]] = []
        outputs = {o.id: (o.outputs[0] if o.outputs else o.id) for o in ops}
        ops_by_id = {o.id: o for o in ops}
        for r in results:
            if not r.ok:
                continue
            lifted = []
            if str(r.tool).startswith("video-editing/"):
                lifted = [lift_observation(r, outputs.get(r.op_id))]
            elif str(r.tool).startswith("audio-production/"):
                lifted = [lift_audio_observation(r, outputs.get(r.op_id)), lift_audio_measurement(r, outputs.get(r.op_id))]   # probe + the NORMALIZE re-measurement
            elif str(r.tool).startswith("color-grading/"):
                lifted = [lift_color_observation(r, outputs.get(r.op_id))]
            elif str(r.tool).startswith("motion-graphics/"):
                lifted = [lift_graphics_observation(r, outputs.get(r.op_id))]
            elif str(r.tool).startswith("subtitle/"):
                lifted = [lift_subtitle_result(r, outputs.get(r.op_id))]
            elif str(r.tool).startswith("nle-bridge/"):   # ADR-089: the written files with their sha256 / re-read check, every loss warning, relink facts
                lifted = [lift_nle_observation(r, outputs.get(r.op_id))]
            elif str(r.tool).startswith("voice-enhance/"):   # ADR-073: engine attribution / licences, parameters, warnings, stem facts
                lifted = [lift_voice_observation(r, outputs.get(r.op_id))]
            elif str(r.tool).startswith("dubbing/"):   # ADR-085: engine licences, obligations (credit / watermark), consent summary, fit, output facts
                lifted = [lift_dub_observation(r, outputs.get(r.op_id))]
            elif str(r.tool).startswith("thumbnail/"):
                lifted = [lift_thumbnail_observation(r, outputs.get(r.op_id))]
            elif str(r.tool).startswith("imagemagick-skill/"):   # ADR-077: the prepared overlay image (operation, backend, size, sha256)
                lifted = [lift_image_observation(r, outputs.get(r.op_id))]
            elif str(r.tool).startswith("qc/"):
                qop = ops_by_id.get(r.op_id)
                lifted = [lift_qc_report(r, (str(qop.args.get("input")) if qop is not None and qop.args.get("input") else None) or r.op_id)]
            for obs in lifted:
                if obs is not None:
                    d = obs.to_dict()
                    d["operation"] = r.op_id
                    out.append(d)
        return out

    # ---- artifacts (ADR-022): registration after QA, delivery promotion, archive
    def artifact_store(self) -> ArtifactStore:
        return ArtifactStore(self.workspace)

    def _register_artifacts(self, ir: ProjectIR, ir_path: str, job: Job, ops, paths: Dict[str, str], qa) -> List[Artifact]:
        """Every planned delivery output that the execution produced becomes a registered Artifact: identity from
        (project, plan, logical name, sha256), links to the job / operations / production step / decisions, QA status and
        the initial stage (candidate when QA is not FAIL, working otherwise). A missing or unreadable output is an error."""
        d = ir.doc
        st = self.artifact_store()
        out: List[Artifact] = []
        planned = {o["logical"]: o for o in d["plan"].get("outputs") or []}
        qc_enabled = bool(((d.get("qa") or {}).get("qc") or {}).get("enabled"))
        warn_promotion = str(next((x["params"].get("warn_promotion") for x in d["decisions"] if x["subject"] == "qc.check" and x["status"] != "REJECTED"), WARN_PROMOTION_DEFAULT) or WARN_PROMOTION_DEFAULT).upper()
        rows: List[Dict[str, Any]] = []   # (logical, type, sources, format) of every planned output the execution produced: deliverables, sidecars, thumbnails
        for subject in delivery_subjects(d):   # each asset, or the concat programme made of several sources (ADR-029)
            asset_id = subject["id"]
            for t in d["delivery"]["targets"]:
                logical = f"{asset_id}_delivery_{t['id']}"
                if logical not in paths:
                    # no preset, nothing upstream touched the subject, and no video stream to stream-copy
                    # (a genuinely untouched pure-audio subject on the audio-production path): `compiler.delivery()`
                    # recorded no path for it (an untouched source lives outside the workspace, so there is no
                    # in-workspace file yet to register as an Artifact)
                    continue
                rows.append({"logical": logical, "type": t.get("artifact_type", "MASTER"), "sources": list(subject["sources"]), "format": planned.get(logical, {}).get("format") or t.get("preset") or "", "target": t["id"], "target_decision_ids": list(t.get("decision_ids") or [])})
                if t.get("key") and f"{logical}_key" in paths:   # ADR-162: the key of a key-fill pair, a deliverable of the same target
                    rows.append({"logical": f"{logical}_key", "type": t.get("artifact_type", "MASTER"), "sources": list(subject["sources"]), "format": "key-fill:key", "target": f"{t['id']}_key",
                                 "target_decision_ids": list(t.get("decision_ids") or [])})
            for o in d["plan"].get("outputs") or []:   # finishing outputs of the subject (ADR-031): the subtitle sidecar and the thumbnail; the editor timeline (ADR-052)
                if o.get("role") in ("CAPTIONS", "THUMBNAIL", "THUMBNAIL_LAYERS", "NLE_LAYERS", "TIMELINE", mic_task.TRACKS_ROLE) and (o.get("expected") or {}).get("source") == asset_id and o["logical"] in paths:
                    rows.append({"logical": o["logical"], "type": o["role"], "sources": list(subject["sources"]), "format": o.get("format") or "", "target": o["role"].lower()})
        for row in rows:
            logical, t = row["logical"], {"id": row["target"], "preset": row["format"], "artifact_type": row["type"]}
            if True:
                path = paths[logical]
                chk = st.integrity(path)
                if not chk["ok"]:
                    raise ArtifactError(chk["error"].split(":")[0], f"{logical}: {chk['error']} ({path})")
                items = [i for i in qa.items if i.artifact == logical]
                statuses = {i.status for i in items}
                art_qa = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else ("PASS" if items else "UNKNOWN"))
                # the gate covers deliverables and sidecars by their own reports (no admitted report → FAIL, never promoted on silence); a thumbnail is
                # covered only as a member of its deliverable set (ADR-065), a timeline not at all
                qc_verdict: Optional[str] = qc_verdict_of(items, gated=row["type"] not in ("THUMBNAIL", "THUMBNAIL_LAYERS", "NLE_LAYERS", "TIMELINE", mic_task.TRACKS_ROLE)) if qc_enabled else None
                exp = next((o for o in ops if o.skill in ("delivery_export", "subtitle_generation", "timeline_export", mic_task.TRACKS_SKILL) + THUMBNAIL_SKILLS and logical in o.outputs), None)
                # a no-preset deliverable is an alias (compiler.delivery(): "the last processed intermediate
                # is the deliverable") — no op names `logical` itself, so also credit whichever real op's
                # output resolved to this same on-disk path, or a processed deliverable would misreport as
                # if no operation and no decision had ever touched it
                chain = [o for o in ops if logical in o.outputs or logical in o.inputs or any(paths.get(x) == path for x in o.outputs)]
                step = next((s for s in d["plan"].get("steps") or [] if logical in (s.get("outputs") or [])), None)
                probe = next((m for m in qa.measurements if str(m.get("tool", "")).endswith("/probe") and (m.get("args") or {}).get("inputs") == [path]), None)
                media = {"measured_by": probe.get("tool")} if probe else {}
                media.update({i.name: i.observed for i in items if i.layer in ("video", "audio") and i.kind != "judgement"})   # QA facts (codec / stream / duration …)
                a = Artifact(path=path, type=row["type"], hash=chk["sha256"], source=list(row["sources"]), generation=1,
                             tool=exp.tool if exp else "", tool_version=tool_version_of(d["source"]["tool_versions"], exp.tool) if exp else "",
                             capability_id=exp.skill if exp else "", provider_id=(exp.tool.split("/", 1)[0] if exp and exp.tool else ""),
                             derived_from=[s for s in row["sources"] if st.get(s) is not None],
                             qa_status=art_qa, stage=stage_for(art_qa, qc_verdict, warn_promotion),
                             id=artifact_id(d["project"]["id"], d["plan"].get("id", ""), logical, chk["sha256"]),
                             logical_name=logical, project_id=d["project"]["id"], plan_id=d["plan"].get("id", ""), plan_version=ir.version, job_id=job.id, jobs=[job.id],
                             format=row["format"], size=chk["size"], media=media,
                             name=delivery_name(d["delivery"].get("naming") or "", {"project": d["project"]["name"], "target": t["id"], "version": f"v{ir.version}", "format": row["format"], "date": str(d["project"].get("created_at", ""))[:10]}, Path(path).suffix.lstrip(".")),
                             operations=[o.id for o in chain], step_id=step["id"] if step else None,
                             decision_ids=sorted({x for o in chain for x in o.decision_ids} | set(row.get("target_decision_ids") or [])),
                             qa={"status": art_qa, "pass": sum(1 for i in items if i.status == "PASS"), "warn": sum(1 for i in items if i.status == "WARN"),
                                 "fail": sum(1 for i in items if i.status == "FAIL"), "items": [i.to_dict() for i in items],
                                 **({"qc": qc_verdict, "qc_warn_promotion": warn_promotion} if qc_enabled else {})},
                             provenance={"ir_path": ir_path, "plan_hash": ir.plan_hash(), "ir_hash": d["provenance"].get("ir_hash"), "provenance_path": str(job.dir / "provenance.json"),
                                         "planned": planned.get(logical)})
                out.append(st.register(a))
        return out

    def artifacts(self, ir: Optional[ProjectIR] = None, job_id: Optional[str] = None) -> List[Dict[str, Any]]:
        st = self.artifact_store()
        return [a.to_dict() for a in st.list(project_id=ir.doc["project"]["id"] if ir else None, job_id=job_id)]

    def artifact(self, art_id: str) -> Dict[str, Any]:
        st = self.artifact_store()
        a = st.get(art_id)
        if a is None:
            raise ArtifactError("ARTIFACT_MISSING", art_id)
        return {**a.to_dict(), "integrity": st.integrity(a.path, a.hash, a.size)}

    def promote_artifact(self, art_id: str, to: str = "final", who: Optional[str] = None, reason: str = "", channel: str = "local") -> Dict[str, Any]:
        """Delivery = promotion to `final` (recorded, no upload); archive = promotion to `archive`. The plan's current review
        state is read from the artifact's IR so a rejected / blocked plan can never deliver."""
        st = self.artifact_store()
        a = st.get(art_id)
        if a is None:
            raise ArtifactError("ARTIFACT_MISSING", art_id)
        pstatus = None
        ir_path = (a.provenance or {}).get("ir_path")
        if ir_path and os.path.exists(ir_path):
            ir = load_ir(ir_path)
            pstatus = plan_status(ir.doc)
            if ir.doc["plan"].get("id") and ir.doc["plan"]["id"] != a.plan_id and to == "final":
                pstatus = "REVIEW"   # the IR moved on to another plan version: this artifact's plan is no longer the current one
        return st.promote(art_id, to, who or _default_who(), reason, plan_status=pstatus, channel=channel).to_dict()

    def archive_artifact(self, art_id: str, who: Optional[str] = None, reason: str = "") -> Dict[str, Any]:
        return self.promote_artifact(art_id, "archive", who, reason)

    @staticmethod
    def contexts_of(doc: Dict[str, Any]) -> List[ProductionContext]:
        return [ProductionContext.from_dict(c) for c in (doc.get("analysis") or {}).get("contexts") or []]

    @staticmethod
    def explain_context(doc: Dict[str, Any], ctx_id: str) -> Dict[str, Any]:
        """Why does the agent think this situation holds? Context → tracks → events (with their timestamps as recorded) →
        observations → tools; plus the inferences that cite its events and the decisions that rest on those inferences."""
        ctx = next((c for c in (doc.get("analysis") or {}).get("contexts") or [] if c["id"] == ctx_id), None)
        if ctx is None:
            raise KeyError(ctx_id)
        events = {e["id"]: e for e in doc["timeline"].get("events") or []}
        obs = {o["id"]: o for o in doc["analysis"].get("observations") or []}
        infs = {i["id"]: i for i in doc["analysis"].get("inferences") or []}
        chain: List[Dict[str, Any]] = [{"level": 0, "kind": "context", "id": ctx["id"], "provenance": ctx.get("provenance"),
                                        "detail": f"{ctx['timeline_id']} {ctx['scope']['start']}–{ctx['scope']['end']} [{'+'.join(sorted(t['event_type'] + '/' + t['subtype'] for t in ctx['tracks'])) or 'nothing'}]"}]
        for t in ctx["tracks"]:
            chain.append({"level": 1, "kind": "track", "id": f"{t['event_type']}/{t['subtype']}", "detail": f"{len(t['event_ids'])} event(s); sources {', '.join(t.get('sources') or [])}"})
            for eid in t["event_ids"]:
                e = events.get(eid)
                if not e:
                    chain.append({"level": 2, "kind": "reference", "id": eid})
                    continue
                chain.append({"level": 2, "kind": "event", "id": eid, "provenance": e.get("provenance"), "detail": f"{e['type']} {e['range'].get('start')}–{e['range'].get('end')} (as recorded)", "source": e.get("source")})
                for oid in e.get("evidence") or []:
                    o = obs.get(oid)
                    if o:
                        chain.append({"level": 3, "kind": "observation", "id": oid, "provenance": o.get("provenance"), "detail": o.get("kind"), "source": o.get("source")})
        citing = [i for i in infs.values() if set(i.get("evidence") or []) & set(ctx["event_ids"]) or ctx["id"] in ((i.get("data") or {}).get("context_ids") or [])]
        for i in citing:
            chain.append({"level": 1, "kind": "inference", "id": i["id"], "provenance": i.get("provenance"), "detail": i.get("statement"), "generator": (i.get("data") or {}).get("generator")})
        inf_ids = {i["id"] for i in citing}
        for d in doc.get("decisions") or []:
            if set(d.get("evidence") or []) & inf_ids:
                chain.append({"level": 2, "kind": "decision", "id": d["id"], "provenance": d.get("provenance"), "detail": f"{d['subject']}: {d['decision']}", "approval": d.get("approval"), "status": d.get("status")})
        return {"context": ctx, "chain": chain, "boundary": "context → inference → decision only; a context never becomes a step, an operation or a command"}

    @staticmethod
    def explain_decision(doc: Dict[str, Any], ref: str) -> List[Dict[str, Any]]:
        """Why was this decided, on what basis, and what does it move? For each decision matching `ref` (id or subject):
        decision (type / rationale / risk / approval / status / provenance) → basis (policy / preference / constraint values with
        provenance, approval resolution, intent, requirements, risk) → evidence chain (inference → contexts → events → observations
        → asset; requirements; rules) → plan steps and IR operations that cite it (Decision → Plan → Step → IR)."""
        decs = [x for x in doc.get("decisions") or [] if x["id"] == ref or x["subject"] == ref]
        if not decs:
            raise KeyError(ref)
        infs = {i["id"]: i for i in doc["analysis"].get("inferences") or []}
        obs = {o["id"]: o for o in doc["analysis"].get("observations") or []}
        events = {e["id"]: e for e in doc["timeline"].get("events") or []}
        ctxs = {c["id"]: c for c in doc["analysis"].get("contexts") or []}
        reqs = {r["id"]: r for r in doc.get("requirements") or []}
        rules = {r["id"]: r for r in ((doc.get("policy") or {}).get("effective") or {}).values()}
        for c in (doc.get("policy") or {}).get("conflicts") or []:
            rules.setdefault(c["constraint"]["id"], c["constraint"]); rules.setdefault(c["attempted"]["id"], c["attempted"])
        reviews = (doc.get("execution") or {}).get("reviews") or {}
        out: List[Dict[str, Any]] = []
        for d in decs:
            chain: List[Dict[str, Any]] = []
            seen: set = set()

            def walk(eid: str, depth: int) -> None:
                if eid in seen:
                    return
                seen.add(eid)
                if eid in infs:
                    i = infs[eid]
                    chain.append({"level": depth, "kind": "inference", "id": eid, "provenance": i.get("provenance"), "detail": i.get("statement"), "confidence": i.get("confidence")})
                    for cid in (i.get("data") or {}).get("context_ids") or []:
                        c = ctxs.get(cid)
                        if c and cid not in seen:
                            seen.add(cid)
                            chain.append({"level": depth + 1, "kind": "context", "id": cid, "provenance": c.get("provenance"),
                                          "detail": f"{c['timeline_id']} {c['scope']['start']}–{c['scope']['end']} [{'+'.join(sorted(t['event_type'] + '/' + t['subtype'] for t in c['tracks'])) or 'nothing'}]"})
                    for x in i.get("evidence") or []:
                        walk(x, depth + 1)
                elif eid in events:
                    e = events[eid]
                    chain.append({"level": depth, "kind": "event", "id": eid, "provenance": e.get("provenance"), "detail": f"{e.get('event_type')}/{e.get('subtype')} {e['range']}", "source": e.get("source")})
                    for cid, c in ctxs.items():
                        if eid in (c.get("event_ids") or []) and cid not in seen:
                            seen.add(cid)
                            chain.append({"level": depth + 1, "kind": "context", "id": cid, "provenance": c.get("provenance"), "detail": f"{c['scope']['start']}–{c['scope']['end']}"})
                    for x in e.get("evidence") or []:
                        walk(x, depth + 1)
                elif eid in obs:
                    o = obs[eid]
                    chain.append({"level": depth, "kind": "observation", "id": eid, "provenance": o.get("provenance", "OBSERVED"), "detail": o.get("kind"), "source": o.get("source")})
                    a = (doc.get("assets") or {}).get(o.get("asset_id")) or {}
                    if o.get("asset_id") and o["asset_id"] not in seen:
                        seen.add(o["asset_id"])
                        chain.append({"level": depth + 1, "kind": "asset", "id": o["asset_id"], "detail": f"{Path(a.get('path', '')).name} sha256 {(a.get('hash') or '-')[:16]}"})
                elif eid in reqs:
                    r = reqs[eid]
                    chain.append({"level": depth, "kind": "requirement", "id": eid, "provenance": r.get("provenance"), "detail": f"{r['key']} = {json.dumps(r.get('value'), default=str)[:80]}", "source": r.get("source")})
                elif eid in rules:
                    r = rules[eid]
                    chain.append({"level": depth, "kind": str(r.get("kind", "rule")).lower(), "id": eid, "provenance": r.get("scope"), "detail": f"{r['key']} = {json.dumps(r.get('value'), default=str)[:80]}", "source": r.get("source")})
                else:
                    chain.append({"level": depth, "kind": "reference", "id": eid})

            for e in d.get("evidence") or []:
                walk(e, 1)
            steps = [s for s in (doc.get("plan") or {}).get("steps") or [] if d["id"] in (s.get("decision_ids") or [])]
            ops = [{"section": sec, "type": op.get("type") or f"delivery.{op.get('id')}", "asset": op.get("asset"), "keep": op.get("keep"), "target_lufs": op.get("target_lufs"), "preset": op.get("preset")}
                   for sec, key in (("video", "operations"), ("audio", "operations"), ("delivery", "targets")) for op in (doc.get(sec) or {}).get(key) or [] if d["id"] in (op.get("decision_ids") or [])]
            out.append({"decision": {k: d.get(k) for k in ("id", "subject", "type", "decision", "reason", "confidence", "risk", "approval", "status", "provenance", "params", "alternatives")},
                        "basis": basis_rows(d), "review": reviews.get(d["id"]), "evidence": chain,
                        "plan": {"steps": [{"id": s["id"], "skill": s["skill"], "tool": s.get("tool"), "status": s.get("status"), "params": s.get("params")} for s in steps], "operations": ops},
                        "executable": d.get("type") in ("REMOVE", "TRANSFORM", "DELIVER") and d.get("approval") != "BLOCK" and d.get("status") not in ("REJECTED", "BLOCKED"),
                        "boundary": "inference = what is happening; decision = what production should do; plan / IR = how it is executed; no command line or tool argument exists at this layer"})
        return out

    @staticmethod
    def explain_observation(doc: Dict[str, Any], obs_id: str) -> Dict[str, Any]:
        """Why does this observation exist? Observation → Skill package → tool → (engine → model for a transcript) → asset identity
        (fingerprint) → analysis request → the events derived from it. Facts only: no inference or decision is part of this chain."""
        o = next((x for x in doc["analysis"]["observations"] if x["id"] == obs_id or x.get("external_id") == obs_id), None)
        if o is None:
            raise KeyError(obs_id)
        asset = doc["assets"].get(o["asset_id"]) or {}
        analysis = next((a for a in doc["analysis"].get("analyses") or [] if a.get("analysis_id") == o.get("analysis_id")), None)
        row = next((r for r in (analysis or {}).get("rows", []) if r.get("kind") == o["kind"] and r.get("asset_id") == o["asset_id"]), None)
        chain = [{"level": 0, "kind": "observation", "id": o["id"], "provenance": o.get("provenance"), "detail": f"{o['kind']} observed_at {o.get('observed_at')}", "source": o.get("source")},
                 {"level": 1, "kind": "skill", "id": o.get("skill") or o["source"].split("/", 1)[0], "detail": f"version {o.get('skill_version') or '-'}", "source": o.get("source")},
                 {"level": 2, "kind": "tool", "id": o.get("tool") or o["source"].split("@", 1)[0], "detail": f"external id {o.get('external_id') or '-'}; cache {json.dumps(o.get('cache') or {}, sort_keys=True)}"}]
        params = o.get("parameters") or {}
        if o["kind"] == "transcript":
            tr = o.get("data") or {}
            prov = tr.get("provenance") or {}
            chain.append({"level": 3, "kind": "engine", "id": f"{tr.get('engine')}@{tr.get('engine_version')}", "detail": f"execution_mode {prov.get('execution_mode')}; requires no interpretation"})
            chain.append({"level": 4, "kind": "model", "id": str(prov.get("model")), "detail": f"model_version {prov.get('model_version') or '-'}; parameters {json.dumps(prov.get('parameters') or {}, sort_keys=True, ensure_ascii=False)}"})
            chain.append({"level": 5, "kind": "transcript", "id": str(tr.get("id")), "detail": f"language {tr.get('language')} ({tr.get('language_source')}), {len(tr.get('segments') or [])} segment(s), speaker_id always null (no diarization)"})
        elif params:
            chain.append({"level": 3, "kind": "parameters", "id": "-", "detail": json.dumps(params, sort_keys=True, ensure_ascii=False)})
        chain.append({"level": 6, "kind": "asset", "id": o["asset_id"], "detail": f"{Path(asset.get('path', '')).name} sha256 {(asset.get('hash') or '-')[:16]}; observation fingerprint {(o.get('fingerprint') or '-')[:16]}",
                      "shared_identity": bool(asset.get("hash")) and (o.get("fingerprint") or "") == asset.get("hash")})
        if analysis:
            chain.append({"level": 7, "kind": "analysis", "id": analysis["analysis_id"], "detail": f"{analysis['request']['strategy']} by {analysis.get('analyzer')}; row {json.dumps({k: row.get(k) for k in ('status', 'cache_hit', 'cache_owner')}, sort_keys=True) if row else '-'}"})
        events = [e for e in doc["timeline"]["events"] if o["id"] in (e.get("evidence") or [])]
        ev_ids = {e["id"] for e in events}
        for e in events:
            chain.append({"level": 8, "kind": "event", "id": e["id"], "provenance": e.get("provenance"), "detail": f"{e['type']} {e['range'].get('start')}–{e['range'].get('end')}", "source": e.get("source")})
        for c in (doc.get("analysis") or {}).get("contexts") or []:
            if ev_ids & set(c.get("event_ids") or []):
                chain.append({"level": 9, "kind": "context", "id": c["id"], "provenance": c.get("provenance"), "detail": f"{c['scope']['start']}–{c['scope']['end']} [{'+'.join(sorted(t['event_type'] + '/' + t['subtype'] for t in c['tracks']))}]"})
        return {"observation": o, "chain": chain, "events": [e["id"] for e in events], "asset": {"id": o["asset_id"], "path": asset.get("path"), "hash": asset.get("hash")},
                "boundary": "observation → event only; no inference, decision, plan step or command derives from this chain"}

    def explain_artifact(self, art_id: str) -> Dict[str, Any]:
        """Artifact → job → operations → production step → decisions → inferences → events → observations."""
        from .agent.production_plan import explain_step
        a = self.artifact(art_id)
        chain: Dict[str, Any] = {"artifact": a, "jobs": a["jobs"], "operations": [], "step": None}
        pp = (a.get("provenance") or {}).get("provenance_path")
        if pp and os.path.exists(pp):
            prov = json.loads(Path(pp).read_text(encoding="utf-8"))
            chain["operations"] = [e for e in prov.get("operations", []) if a["path"] in (e.get("output") or []) or (e.get("skill") == "delivery_check" and a["path"] in (e.get("input") or []))]
        ir_path = (a.get("provenance") or {}).get("ir_path")
        if ir_path and os.path.exists(ir_path) and a.get("step_id"):
            ir = load_ir(ir_path)
            if ir.doc["plan"].get("id") == a["plan_id"]:
                try:
                    chain["step"] = explain_step(ir.doc, a["step_id"])
                except KeyError:
                    chain["step"] = None
            else:
                snap = snapshot_path(ir_path, a["plan_version"])
                if snap and os.path.exists(snap):
                    try:
                        chain["step"] = explain_step(load_ir(snap).doc, a["step_id"])
                    except KeyError:
                        chain["step"] = None
        return chain

    def check(self, path: str, platform: str = "custom", qc: bool = False) -> Dict[str, Any]:
        """probe + platform compliance of a file; with `qc` also the qc-skill report (kind delivery for a video file, audio otherwise),
        admitted only when its fingerprint is the file's sha256 as this agent computes it (ADR-032)."""
        adapter = self.adapter([str(Path(path).resolve().parent)])
        tools = self.tools_for(adapter)
        self.require_tools(tools, ["media_probe", "delivery_check"], adapter)
        pr = adapter.measure(tools["media_probe"], {"inputs": [str(Path(path).resolve())]})
        ck = adapter.measure(tools["delivery_check"], {"input": str(Path(path).resolve()), "platform": platform})
        out: Dict[str, Any] = {"probe": pr.data if pr.ok else {"error": pr.stderr_tail}, "check": ck.data if ck.data else {"error": ck.stderr_tail}}
        if qc:
            from .agent.qc import admit
            from .tools.skill_process import sha256_file
            self.require_tools(tools, ["qc_check"], adapter)
            facts = pr.data.get("observation", {}).get("data", pr.data) if pr.ok and isinstance(pr.data, dict) else {}
            kind = "delivery" if (facts or {}).get("video") else "audio"
            rules = {"delivery": {"require_video": True}} if kind == "delivery" else {"audio": {"require_audio_stream": True}}
            r = adapter.measure(tools["qc_check"], {"input": str(Path(path).resolve()), "kind": kind, "rules": rules, "cache_policy": "bypass"})
            problems = admit(r.data, sha256_file(str(Path(path).resolve())), kind) if r.ok else [f"{(r.data.get('error') or {}).get('code')}: {(r.data.get('error') or {}).get('message')}"]
            out["qc"] = {"admitted": not problems, "problems": problems, "verdict": r.data.get("verdict") if r.ok and not problems else None,
                         "checks": r.data.get("checks") if r.ok else [], "findings": r.data.get("findings") if r.ok else [], "report_id": r.data.get("report_id") if r.ok else None}
        return out

    @staticmethod
    def explain_pipeline(doc: Dict[str, Any], job: Optional[Dict[str, Any]] = None, provenance: Optional[Dict[str, Any]] = None, artifacts: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """The whole causal chain of a project, level by level (ADR-031): Request → Requirements → Observations → Events → Inferences →
        Decisions → ProductionPlan steps → IR operations → Skill → Capability → Tool → Execution (the job's operations) → QA → Artifacts.
        Every row carries the ids it rests on, so any link can be followed with the specific `explain --decision / --step / --artifact`."""
        req = doc.get("request") or {}
        rows: List[Dict[str, Any]] = [{"level": "request", "id": "request", "detail": (req.get("raw") or "")[:200], "args": {k: v for k, v in (req.get("args") or {}).items() if k != "inputs"},
                                       "inputs": [Path(p).name for p in (req.get("args") or {}).get("inputs") or []]}]
        for r in doc.get("requirements") or []:
            rows.append({"level": "requirement", "id": r["id"], "detail": f"{r['key']} = {json.dumps(r.get('value'), default=str)[:80]}", "provenance": r.get("provenance"), "source": r.get("source")})
        for o in (doc.get("analysis") or {}).get("observations") or []:
            rows.append({"level": "observation", "id": o["id"], "detail": f"{o.get('kind')} on {o.get('asset_id')}", "source": o.get("source"), "skill": o.get("skill"), "tool": o.get("tool"), "provenance": o.get("provenance")})
        for e in (doc.get("timeline") or {}).get("events") or []:
            rows.append({"level": "event", "id": e["id"], "detail": f"{e.get('type')} {e.get('range', {}).get('start')}–{e.get('range', {}).get('end')} on {e.get('timeline_id')}", "evidence": list(e.get("evidence") or []), "provenance": e.get("provenance") or e.get("kind")})
        for i in (doc.get("analysis") or {}).get("inferences") or []:
            rows.append({"level": "inference", "id": i["id"], "detail": i.get("statement"), "evidence": list(i.get("evidence") or []), "provenance": i.get("provenance"), "confidence": i.get("confidence")})
        for x in doc.get("decisions") or []:
            rows.append({"level": "decision", "id": x["id"], "detail": f"{x['subject']}: {x['decision']}", "type": x.get("type"), "approval": x.get("approval"), "status": x.get("status"),
                         "evidence": list(x.get("evidence") or []), "provenance": x.get("provenance")})
        steps = (doc.get("plan") or {}).get("steps") or []
        for s in steps:
            rows.append({"level": "step", "id": s["id"], "detail": f"{s['skill']} → {s.get('tool') or '-'}", "skill": s["skill"], "tool": s.get("tool"), "package": (s.get("tool") or "").split("/", 1)[0] or None,
                         "decisions": list(s.get("decision_ids") or []), "depends_on": list(s.get("depends_on") or []), "inputs": list(s.get("inputs") or []), "outputs": list(s.get("outputs") or []), "status": s.get("status")})
        for sec in ("video", "audio", "color", "graphics", "captions"):
            for op in (doc.get(sec) or {}).get("operations") or []:
                rows.append({"level": "operation", "id": f"{sec}.{op.get('type')}@{op.get('asset')}", "detail": f"{op.get('type')} on {op.get('asset')}", "section": sec, "decisions": list(op.get("decision_ids") or []),
                             "input": op.get("input") or op.get("inputs"), "output": op.get("output")})
        for t in (doc.get("delivery") or {}).get("targets") or []:
            rows.append({"level": "operation", "id": f"delivery.{t['id']}", "detail": f"deliver {t['id']} ({t.get('preset') or 'source'} / {t.get('platform')})", "section": "delivery", "decisions": list(t.get("decision_ids") or [])})
        qc = (doc.get("qa") or {}).get("qc") or {}
        if qc.get("enabled"):
            rows.append({"level": "operation", "id": "qa.qc", "detail": f"QC gate on {', '.join(sorted(qc.get('subjects') or {}))} (+ {len(qc.get('sidecars') or {})} sidecar(s))", "section": "qa", "decisions": list(qc.get("decision_ids") or [])})
        for s in steps:   # Skill → Capability → Tool: what the step needs and what package executes it (from the registry vocabulary recorded in the plan)
            rows.append({"level": "skill", "id": s["skill"], "detail": f"registry skill {s['skill']} selected {s.get('tool') or 'no tool'}", "step": s["id"], "tool": s.get("tool")})
        versions = (doc.get("source") or {}).get("tool_versions") or {}
        for pkg in sorted({(s.get("tool") or "").split("/", 1)[0] for s in steps if s.get("tool")}):
            rows.append({"level": "capability", "id": pkg, "detail": f"package {pkg} {versions.get(pkg, '?')}", "version": versions.get(pkg)})
        for tool in sorted({s.get("tool") for s in steps if s.get("tool")}):
            rows.append({"level": "tool", "id": str(tool), "detail": f"tool {tool} ({str(tool).split('/', 1)[0]} {versions.get(str(tool).split('/', 1)[0], '?')})"})
        for e in (provenance or {}).get("operations") or []:
            res = e.get("result") or {}
            rows.append({"level": "execution", "id": e.get("idempotency_key") or e.get("what"), "detail": f"{e.get('what')} {'ok' if res.get('ok') else 'FAILED' if res else 'not run'} ({res.get('seconds', 0)} s, {res.get('attempts', 0)} attempt(s))",
                         "skill": e.get("skill"), "tool": e.get("tool"), "tool_version": e.get("tool_version"), "decisions": list(e.get("decision") or []), "inputs": e.get("input"), "outputs": e.get("output"),
                         "skill_result": {k: v for k, v in (e.get("skill_result") or {}).items() if k in ("status", "operation_id", "artifact")}})
        for i in ((provenance or {}).get("qa") or {}).get("items") or []:
            rows.append({"level": "qa", "id": f"{i.get('layer')}.{i.get('name')}@{i.get('artifact')}", "detail": f"{i.get('status')} observed {json.dumps(i.get('observed'), default=str)[:60]} expected {json.dumps(i.get('expected'), default=str)[:60]}", "artifact": i.get("artifact"), "status": i.get("status")})
        for a in artifacts or []:
            rows.append({"level": "artifact", "id": a.get("id"), "detail": f"{a.get('logical_name')} {a.get('type')} sha256 {(a.get('hash') or '')[:16]} qa {a.get('qa_status')} stage {a.get('stage')}", "step": a.get("step_id"),
                         "decisions": list(a.get("decision_ids") or []), "qc": (a.get("qa") or {}).get("qc"), "stage": a.get("stage")})
        levels = ["request", "requirement", "observation", "event", "inference", "decision", "step", "operation", "skill", "capability", "tool", "execution", "qa", "artifact"]
        return {"levels": levels, "rows": rows, "counts": {lv: sum(1 for r in rows if r["level"] == lv) for lv in levels}, "job": (job or {}).get("id"),
                "boundary": "request → requirements → observations → events → inferences → decisions → plan steps → IR operations → skill → capability → tool → execution → QA → artifacts; "
                            "no level generates a command: tools are named by the registry, arguments by the compiler, commands by the Skills"}


# ADR-087: publish-skill codes after which nothing was published (refused before the network, or the platform's quota / daily limit): a human may run
# `video-agent publish` again. Any other failure (interrupted, rejected, partial, an unreadable result, a timeout) may have published: never again.
SAFE_REATTEMPT = ("INVALID_ARGUMENT", "INPUT_NOT_FOUND", "UNKNOWN_PLATFORM", "CONFIRM_MISMATCH", "METADATA_INVALID", "CREDENTIALS_MISSING", "KEYCHAIN_UNAVAILABLE",
                  "KEYCHAIN_ERROR", "AUTH_FAILED", "QUOTA_EXCEEDED", "UPLOAD_LIMIT_EXCEEDED", "NOT_IMPLEMENTED")
DEFAULT_MAX_AI_CALLS = 4   # per project; policy key analysis.budget.max_ai_calls
REQUIREMENT_PREFIXES = ("edit.", "audio.", "silence.", "delivery.", "analysis.", "subtitle", "thumbnail", "color.", "motion.", "qc", "provider.", "sync.", "job.", "voice.", "dub.", "speakers.", *measurements_task.PREFIXES, "publish.", "shorts.", "slides.", "bgm.", "remotion.", HTML_LAYER_PREFIX, "document.", verify_task.PREFIX, transcribe_task.PREFIX, edit_view_task.KEY, *motion_brief_task.PREFIXES)
# keys that match a REQUIREMENT_PREFIXES prefix but are never a real per-request lever: never-write-the-source is
# policy/rules.py's hardcoded, non-overridable sys.preserve_source CONSTRAINT (ADR-022's workspace boundary,
# structurally enforced by ArtifactStore.check_path() regardless of any requirement), not something a request can
# turn on or off. Rejected explicitly rather than silently accepted-and-ignored, since silently accepting a
# `--set` that looks like it disables a safety guarantee is worse than rejecting an unknown key.
DEAD_REQUIREMENT_KEYS = {"delivery.preserve_source"}
_FINISHING_PREFIXES = ("edit.", "audio.", "subtitle", "thumbnail", "color.", "motion.", "qc")
# Two genuinely different key surfaces share these 7 prefixes, and only the first was ever validated:
# (1) "switch" keys, read via `m.get()`/the Requirement map inside parse_edit_requirements() and its siblings below (plus
#     a handful of pre-existing keys read directly in agent/decision.py, agent/intent.py and analysis_request() above --
#     edit.trim_leading_silence / edit.trim_trailing_silence / edit.precision / audio.normalize /
#     audio.loudness.target_lufs / audio.loudness.true_peak predate ADR-029/030's own REQUIREMENT_KEYS constants). An
#     unrecognised key here is the severe failure: the whole feature silently never happens (found via real-data testing
#     with `--set subtitle.generate=true` -- the real switch is bare `subtitle`; `subtitle.generate` only names the
#     internal decision subject -- which produced no decision, no error and no subtitles, plan still APPROVED).
# (2) "policy default" keys, read via `resolve_setting(rules, "<key>", default)` / `rules.get(...)`, sourced from
#     `_request_rules()` below, which -- by design, and unlike this function -- accepts *any* key matching these 7
#     prefixes with zero validation and just lets resolve_setting() fall back to its default on a miss. This covers
#     every `<subject>.approval` key (decision.py / decision_finishing.py APPROVAL_KEYS' values, not their dict keys --
#     those are internal decision subjects, e.g. "video.concat" or "subtitle.generate", never a requirement key
#     themselves) plus thumbnail.at_ratio/qc.warn.promotion/subtitle.format's own default and the motion element
#     start/duration defaults (keyed by the internal ELEMENT_TYPES name, e.g. "motion.text_overlay.start" -- distinct
#     from the real user-facing "motion.text.start" switch key in MOTION_KEYS; a separate, minor naming inconsistency,
#     not fixed here). This surface intentionally tolerates an unrecognised key (it just keeps the default), so it must
#     never be rejected as unknown -- only enumerated here so it is not mistaken for (1) and rejected by mistake.
_MOTION_DEFAULT_KEYS = {f"motion.{typ}.{field}" for typ in ELEMENT_TYPES for field in ("start", "duration")}
_APPROVAL_REQUIREMENT_KEYS = {v[0] for v in list(_DECISION_APPROVAL_KEYS.values()) + list(_FINISHING_APPROVAL_KEYS.values()) if v[0].startswith(_FINISHING_PREFIXES)}
_POLICY_DEFAULT_KEYS = {"audio.loudness.tolerance_lu", "thumbnail.at_ratio", WARN_PROMOTION_KEY} | _MOTION_DEFAULT_KEYS | _APPROVAL_REQUIREMENT_KEYS
_SWITCH_REQUIREMENT_KEYS = frozenset(   # surface (1): what a request asks for
    {k for keys in _EDIT_REQUIREMENT_KEYS.values() for k in keys}
    | {"edit.trim_leading_silence", "edit.trim_trailing_silence", "edit.precision"}
    | set(_AUDIO_REQUIREMENT_KEYS)
    | {"audio.normalize", "audio.loudness.target_lufs", "audio.loudness.true_peak"}
    | set(_SUBTITLE_REQUIREMENT_KEYS)
    | set(COLOR_KEYS)
    | {k for keys in MOTION_KEYS.values() for k in keys}
    | set(MOTION_OPTION_KEYS)   # ADR-102: motion.style / .brand_kit / .themes / .theme / .reserved_regions
    | set(_THUMBNAIL_REQUIREMENT_KEYS)
    | {"qc"}
    | set(QC_REFERENCE_KEYS)   # ADR-058: qc.reference_video / qc.reference_metrics / qc.min_*
    | set(_TAKES_REQUIREMENT_KEYS)
    | set(ytp_task.REQUIREMENT_KEYS)   # ADR-161: edit.youtube_pass and its refinements
    | set(dpresets_task.REQUIREMENT_KEYS)   # ADR-162: delivery.preset and its refinements
    | set(word_cut_task.REQUIREMENT_KEYS)   # ADR-109: edit.word_cut and its pre / post roll
    | set(semantic_task.REQUIREMENT_KEYS)   # ADR-142: edit.semantic_delete and its kinds / protected terms / the user's instruction
    | set(edit_view_task.REQUIREMENT_KEYS)   # ADR-143: edit_view and its size / pause / images
    | set(_FACE_REQUIREMENT_KEYS)   # ADR-090: edit.redact_faces and its refinements
    | set(mic_task.REQUIREMENT_KEYS)   # ADR-134: audio.microphones, audio.automix(.*), audio.language_tracks(.*)
)
# ADR-112: the opt-in qc-skill checks of a stinger join and a looped bed. Known keys, but not a brief's (or a stored preference's): the limits are
# QA policy, which only an explicit --set states
_QC_CHECK_KEYS = frozenset(qc_checks_task.REQUIREMENT_KEYS)
_FINISHING_REQUIREMENT_KEYS = _SWITCH_REQUIREMENT_KEYS | _POLICY_DEFAULT_KEYS | _QC_CHECK_KEYS
# ADR-061: the keys a brief (`plan --brief`) may yield, derived from the --set vocabulary above rather than listed by hand: every key
# `_check_edit_requirements` recognises as a switch / refinement (surface (1)), plus delivery.timeline -- so not (1') the policy-default
# surface (approval policies, qc.warn.promotion, tolerance / ratio defaults: a brief never sets how much review a decision gets) -- minus (2) keys whose value
# is a file path (overlay / joined still (ADR-070) / LUT / graphics image or clip / QC master: only the user names a file the agent may read) and (3) job.* and
# provider.* (handoffs and tool choice stay explicit). Everything else `--set` takes, a brief may yield.
_PATH_REQUIREMENT_KEYS = frozenset(set(_THUMBNAIL_PATH_KEYS) | {"edit.overlay", "edit.image_insert", "color.lut", "motion.image", "motion.video", "qc.reference_video",
                                    "edit.concat.stinger", "edit.condense", "edit.retakes", "edit.transcript_edit", "edit.selects", "edit.ai_generated", "motion.layer", "motion.themes",
                                    "subtitle.fonts_dir", "edit.takes.script"} | set(mic_task.PATH_KEYS) | {mic_task.PRESET_KEY})   # ADR-107: the fonts directory   # ADR-102: the layer clip, the theme files   # ADR-099: the stinger, the proposals file, the declared inputs
BRIEF_REQUIREMENT_KEYS = frozenset((_SWITCH_REQUIREMENT_KEYS - _PATH_REQUIREMENT_KEYS - {semantic_task.EXPLICIT_KEY}) | {TIMELINE_KEY} | set(chapters_task.REQUIREMENT_KEYS))   # ADR-137: chapters; ADR-142: a brief never gives the instruction to remove words


def _checkout_root(skill: Any) -> Optional[str]:
    """The checkout directory of a located Skill (None for a console script): what thumbnail-skill's variants take as their qc-skill (ADR-104)."""
    return str(skill.root) if skill is not None and getattr(skill, "root", None) else None


def _plan_error(cls: str, code: str, reason: str) -> Dict[str, Any]:
    """ADR-140: a render refused before any tool ran, in the same shape as a tool failure's error."""
    from .execution.recovery import ERROR_CLASS_FIX
    return {"error_class": cls, "code": code, "recovery_class": None, "retry_helps": False, "fix": ERROR_CLASS_FIX[cls], "tool": None, "op": None, "reason": reason}


def _check_requirement_keys(user_requirements: Dict[str, Any], base: Optional[Dict[str, Any]] = None, blank: bool = False) -> None:
    """The --set gate shared by plan / revise / a brief's keys: a known prefix, not a dead key, then the per-key checks. `blank` (ADR-150): the keys of a
    production with no source media -- the motion slots (motion.duration / .bpm, aspect, loop, alpha, brand.kit, font) and `motion.style` as the
    renderers' contracts list it; with footage the slots are refused and `motion.style` is motion-graphics-skill's preset (ADR-102)."""
    if offload_task.has_offload_keys(user_requirements or {}):   # ADR-066: the offload of a card folder is its own plan
        raise ValueError(f"{', '.join(sorted(k for k in user_requirements if k.startswith(offload_task.PREFIX)))}: ingest.* keys plan the offload of a card folder; "
                         "give the card folder as the only input (plan the edit on the verified copies afterwards)")
    bad = [k for k in (user_requirements or {}) if not k.startswith(REQUIREMENT_PREFIXES) or k in DEAD_REQUIREMENT_KEYS]
    if bad:
        raise ValueError(f"unknown requirement key(s): {', '.join(bad)}; allowed prefixes: {', '.join(REQUIREMENT_PREFIXES)}")
    if blank:
        motion_brief_task.check_blank(user_requirements or {})
        _check_edit_requirements({k: v for k, v in (user_requirements or {}).items() if k not in motion_brief_task.SLOT_KEYS and k != motion_brief_task.STYLE_KEY}, base)
        return
    motion_brief_task.refuse_with_footage(user_requirements or {})
    _check_edit_requirements(user_requirements or {}, base)


_SWITCH_OR_AUTO = (True, False, "auto")
_CORE_VALUE_CHECKS = {   # the six keys older than ADR-029's REQUIREMENT_KEYS constants, read directly by decision.py / intent.py
    "edit.trim_leading_silence": lambda v: v in _SWITCH_OR_AUTO, "edit.trim_trailing_silence": lambda v: v in _SWITCH_OR_AUTO,
    "audio.normalize": lambda v: v in _SWITCH_OR_AUTO, "edit.precision": lambda v: v in ("frame", "keyframe-ok", "auto", "smart"),   # ADR-099: auto; ADR-106: smart
    "audio.loudness.target_lufs": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and -70.0 <= float(v) <= -5.0,
    "audio.loudness.true_peak": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and -9.0 <= float(v) <= 0.0,
}
_CORE_VALUE_HINTS = {"edit.trim_leading_silence": "true / false / auto", "edit.trim_trailing_silence": "true / false / auto", "audio.normalize": "true / false / auto",
                     "edit.precision": "frame / keyframe-ok / auto / smart", "audio.loudness.target_lufs": "a number of LUFS from -70 to -5", "audio.loudness.true_peak": "a number of dBTP from -9 to 0"}


def _check_core_values(user_requirements: Dict[str, Any]) -> None:
    """ADR-061: a value one of these keys cannot use is refused before analysis, not read as `nothing asked` (or a float() crash)."""
    for k, ok in _CORE_VALUE_CHECKS.items():
        if k in user_requirements and not ok(user_requirements[k]):
            raise ValueError(f"{k} must be {_CORE_VALUE_HINTS[k]}, got {user_requirements[k]!r}")


def _check_precision_conflict(reqs: Dict[str, Any]) -> None:
    """ADR-099 / ADR-106: the segment cache renders frame-precision cuts, so it cannot be combined with another explicit precision. Checked on a
    plan's own keys and, on revise, on the merged keys (a new precision over an earlier cache, or the other way round)."""
    if reqs.get("edit.segment_cache") in (True, "true", "yes", "on", "1") and reqs.get("edit.precision") in ("auto", "keyframe-ok", "smart"):
        raise ValueError(f"edit.segment_cache renders frame-precision cuts; edit.precision={reqs['edit.precision']} asks for another precision (give one of them)")


def _check_edit_requirements(user_requirements: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> None:
    """Explicit `edit.*` requirements are range-checked before any analysis runs (an invalid value is a planning error, not a
    guess and not something a later stage corrects). A key matching one of these 7 namespaces but recognised by neither the
    switch vocabulary nor the policy-default vocabulary above is refused here too -- silently doing nothing is worse than an
    error naming the real keys (`docs/decisions.md` ADR-042)."""
    from .models import Requirement
    keys = [k for k in user_requirements if k.startswith(_FINISHING_PREFIXES)]
    unknown = sorted(k for k in keys if k not in _FINISHING_REQUIREMENT_KEYS)
    unknown += sorted(k for k in user_requirements if k.startswith(TIMELINE_KEY) and k != TIMELINE_KEY)   # ADR-052: e.g. delivery.timeline.format is not a key
    if unknown:
        raise ValueError(f"unknown requirement key(s): {', '.join(unknown)} (matches a recognised namespace but is not a real key there)")
    _check_core_values(user_requirements)
    _check_precision_conflict(user_requirements)
    reqs = [Requirement(key=k, value=user_requirements[k], provenance="USER", source="cli") for k in keys]
    rm = requirement_map(reqs)
    parse_edit_requirements(rm)
    parse_audio_requirements(rm)
    parse_subtitle_requirements(rm)
    parse_color_requirements(rm)
    parse_motion_requirements(rm)
    parse_thumbnail_requirements(rm)
    qc_requested(rm)
    parse_qc_reference(rm)   # ADR-058: the master file exists, metrics are named, thresholds in range, the qc gate is on
    qc_checks_task.check_qc_check_values(user_requirements)   # ADR-112: qc.stinger / qc.loop_seam.* each in range (how they go together: on the effective keys)
    parse_takes_requirements(rm)   # ADR-053: edit.takes / its refinements, range-checked before any analysis runs
    word_cut_task.parse_word_cut_requirements(rm)   # ADR-109: edit.word_cut / its rolls, range-checked before any analysis runs
    semantic_task.parse_semantic_requirements(rm)   # ADR-142: edit.semantic_delete / its kinds, terms and instruction; not together with edit.word_cut
    edit_view_task.parse_view_requirements(rm)   # ADR-143: edit_view / its limits, range-checked before any analysis runs
    check_job_keys(user_requirements)   # ADR-057: job.<skill> names a declared ecosystem job and is a plain switch
    check_nle_keys(user_requirements)   # ADR-089: delivery.nle export | conform, formats from the nle-bridge contract
    check_voice_keys(user_requirements)   # ADR-073: voice.* keys known, in range, with audio.production (and audio.mix for bleed reduction)
    check_face_keys(user_requirements)   # ADR-090: edit.redact_faces and its refinements, in range, refinements only with the switch
    check_dub_keys(user_requirements)   # ADR-085: dub.* keys known, files present, in the contract's limits, reference only with its consent record
    check_speaker_keys(user_requirements)   # ADR-086: speakers.* keys known, counts as diarization-skill checks them
    measurements_task.check_measurement_keys(user_requirements)   # roadmap step 33: text.* / shots.* / speech_regions.* known, in range, refinements with their switch
    shorts_task.check_keys(user_requirements, base)   # ADR-138: shorts.* known, a count, a platform with a vertical preset, lengths in range
    chapters_task.check_keys(user_requirements, base)   # ADR-137: delivery.chapters / its minimum, a switch, in range
    edit_view_task.check_keys(user_requirements)   # ADR-143: edit_view and its limits known, a switch, in range
    check_publish_keys(user_requirements)   # ADR-087: publish.* keys known, an implemented platform, the fields / privacy it takes
    check_slide_keys(user_requirements)   # ADR-091: slides.* keys known, in range, the deck an existing file of a type slide-sync imports
    check_document_keys(user_requirements)   # ADR-095: document.verify an existing non-caption file, the preset one of artifacts-skill's names
    check_remotion_keys(user_requirements)   # ADR-093: remotion.* keys known, a composition that keeps the clock, the user's project and files exist
    check_html_layer_keys(user_requirements, base)   # ADR-114: hyperframes.* only with motion.layer=hyperframes, a template + values or a scene request, segments that add up
    mic_task.check_keys(user_requirements)   # ADR-134: the clip's microphones (files exist, channels, roles, languages), the automix / language-track keys with their switch
    check_bgm_keys(user_requirements)   # ADR-092: bgm.* keys known, one mode, a library folder that is a sound-design library, with audio.production + audio.mix
    verify_task.parse_verify_requirements(user_requirements)   # ADR-110: verify.* keys known, a switch, in range
    transcribe_task.parse_transcribe_requirements(user_requirements)   # ADR-113: transcribe.* keys known, an engine id / a model name / a segmentation mode
    if TIMELINE_KEY in user_requirements:   # ADR-052: none | otio | fcpxml | edl, refused before any analysis runs
        parse_timeline_requirement(requirement_map([Requirement(key=TIMELINE_KEY, value=user_requirements[TIMELINE_KEY], provenance="USER", source="cli")]))


def _takes_requested(user_requirements: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from .models import Requirement
    reqs = [Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in user_requirements.items() if k.startswith("edit.takes")]
    return parse_takes_requirements(requirement_map(reqs))


def _filler_removal_requested(user_requirements: Dict[str, Any]) -> bool:
    """ADR-072: `audio.filler_remove` set to anything but false (the value itself was range-checked by `_check_requirement_keys`)."""
    v = (user_requirements or {}).get("audio.filler_remove")
    return v is not None and v is not False and not (isinstance(v, str) and v.strip().lower() == "false")


def _subtitles_requested(user_requirements: Dict[str, Any]) -> bool:
    from .models import Requirement
    reqs = [Requirement(key=k, value=v, provenance="USER", source="cli") for k, v in user_requirements.items() if k.startswith("subtitle")]
    return bool(parse_subtitle_requirements(requirement_map(reqs))["enabled"])


def _default_who() -> str:
    try:
        import getpass
        return f"user:{getpass.getuser()}"
    except Exception:  # noqa: BLE001
        return "user"


def _request_rules(user_requirements: Dict[str, Any]) -> List[Rule]:
    out = []
    for k, v in user_requirements.items():
        if k.startswith(("audio.", "silence.", "delivery.", "edit.", "subtitle", "thumbnail", "color.", "motion.", "qc", "sync.")):
            out.append(Rule(f"request.{k}", "PREFERENCE", "REQUEST", k, v, "request"))
    return out


def render_report_md(doc: Dict[str, Any], out: Dict[str, Any], job_id: str) -> str:
    lines = [f"# Production report — {doc['project']['name']} (job {job_id})", "", f"Status: **{out['status']}**  profile: {doc['project']['profile']['name']} v{doc['project']['profile']['version']}", "",
             "## Plan", *[f"- {s}" for s in doc["plan"]["summary"]], "", "## Decisions"]
    for d in doc["decisions"]:
        lines.append(f"- [{d['approval']}/{d['risk']}/{d['status']}] **{d['subject']}** → {d['decision']}  \n  {d['reason']} (confidence {d['confidence']:.2f}, evidence {len(d['evidence'])})")
    qa = out.get("qa")
    if qa:
        lines += ["", f"## QA — {qa['status']}"]
        for i in qa["items"]:
            if i["status"] != "PASS":
                lines.append(f"- {i['status']} {i['layer']}/{i['name']}: {i['observed']} (expected {i['expected']}) {i.get('fix_hint', '')}")
        lines.append(f"- {sum(1 for i in qa['items'] if i['status'] == 'PASS')} checks passed, {len(qa['incidents'])} incident(s)")
        for inc in qa["incidents"]:
            lines.append(f"  - {inc['type']} [{inc['severity']}] {inc['possible_cause']} → {inc['recommended_action']}")
        for s in qa.get("sheets", []):
            lines.append(f"- Look: {s}")
    tv = (qa or {}).get("transcript_verification")
    if tv:   # ADR-110: where a person should listen; never a verdict
        lines += ["", f"## Listen and check — {tv['status']} (re-transcribed, {tv['rule']})", f"- {tv['note']}"]
        lines += [f"- warning: {w}" for w in tv.get("warnings") or []]
        for dv in tv.get("deliverables") or []:
            lines.append(f"- {dv.get('artifact')} — {verify_task.summary_line(dv)}" + (f" ({dv.get('language')}, {dv.get('engine')})" if dv.get("engine") else ""))
            lines += [f"  - note: {n}" for n in dv.get("notes") or []]
            for it in dv.get("items") or []:
                src = it.get("source") or {}
                lines.append(f"  - {it['kind']} at {it['output']['start']:.2f}-{it['output']['end']:.2f}s: {it['text']!r}"
                             + (f" (source {src.get('asset_id')} {src.get('start'):.2f}-{src.get('end'):.2f}s)" if src.get("start") is not None else ""))
    if out.get("artifacts"):
        lines += ["", "## Artifacts"]
        for a in out["artifacts"]:
            lines.append(f"- {a['type']} {a['path']} (stage {a['stage']}, qa {a['qa_status']}, sha256 {a['hash'][:12]}…)")
    ob = (out.get("receipt") or {}).get("obligations")
    if ob:   # ADR-085: what the published video has to carry (engine / voice credits, embedded watermarks)
        lines += ["", "## Obligations (carry into the published description or credits)", *[f"- credit: {c}" for c in ob.get("credit") or []],
                  *[f"- watermark: {w.get('name')}" for w in ob.get("watermarks") or []]]
    pub = out.get("publish")
    if pub:   # ADR-087: what render prepared; nothing was uploaded
        lines += ["", f"## Publish to {pub.get('platform')} — {pub.get('status')}", f"- {pub.get('reason') or ''}"]
        if pub.get("status") == "AWAITING_CONFIRMATION":
            lines += [f"- deliverable {pub.get('artifact_id')} (sha256 {str(pub.get('sha256') or '')[:12]}…), metadata {json.dumps(pub.get('metadata'), ensure_ascii=False)}",
                      f"- credentials: {json.dumps((pub.get('dry_run') or {}).get('credentials'), ensure_ascii=False)}",
                      f"- next (a human, once): {pub.get('next')}"]
        for r in (pub.get("plan") or {}).get("rows") or []:
            lines.append(f"  - {r.get('status')} {r.get('check')}: {r.get('value')!r} (limit {r.get('limit')!r}) {r.get('fix') or ''}")
    ex = out.get("execution") or {}
    if out.get("resume"):
        r = out["resume"]
        lines += ["", "## Resume", f"- resumed from job {r['resumed_from']} ({r['prior_state']}), plan {'changed' if r['plan_changed'] else 'unchanged'}, reused {len(ex.get('skipped', []))} operation(s)"]
        for op_id, path in (ex.get("reused") or {}).items():
            lines.append(f"  - {op_id} ← {path}")
    if ex.get("recovery"):
        lines += ["", "## Recovery", *[f"- op {r['op']} attempt {r.get('attempt')}: {r['class']} → {r['action']} ({r['reason']})" for r in ex["recovery"]]]
    return "\n".join(lines) + "\n"


def _write_json(path: Path, doc: Any) -> None:
    """Write a small state file whole (a temporary file renamed over it), so a reader never sees half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
