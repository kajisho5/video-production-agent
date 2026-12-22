"""Split tests/test_integration.py across CI runners, one test class at a time.

    python -m tests.integration_shards --shard 2 --of 6     run shard 2 of 6
    python -m tests.integration_shards --of 6 --check       print the split and verify it, run nothing

The split is computed, not listed: every TestCase class the unittest loader finds in tests.test_integration is put in
exactly one shard, so a new class runs without anyone editing this file or the workflow. A class is never divided: its
methods share setUpClass media and a workspace. SECONDS only balances the shards; a class missing from it gets
DEFAULT_SECONDS and still runs.

Before anything runs, the split is verified against the loader's own list of test ids: every id in exactly one shard.
The chosen shard then runs through `unittest.main`, exactly as `python -m unittest -v <class> <class> ...` would.
"""
from __future__ import annotations

import argparse
import sys
import unittest

MODULE = "tests.test_integration"

# Measured seconds per class: the slowest of the three engine legs in CI run 50966257441 (2026-12-22), setUpClass included. Balance only.
SECONDS = {
    "RealMediaTests": 915, "IntegratedPipelineRealTests": 759, "ShortsSetRealTests": 369,
    "AudioProductionRealTests": 358, "VideoEditingFeaturesRealTests": 345, "VideoEditingOperationsRealTests": 264,
    "MediaAnalysisRealTests": 241, "SubtitleFeaturesRealTests": 160, "VoiceEnhanceRealTests": 150,
    "PreflightRealTests": 142, "ChunkedRenderRealTests": 119, "SfxRealTests": 116, "DeadlineRealTests": 115,
    "DeliveryPresetsRealTests": 110, "SubtitleMuxRealTests": 107, "ThumbnailFeaturesRealTests": 105,
    "SpeakerPunchInRealTests": 97, "MotionGraphicsFeaturesRealTests": 92, "NleBridgeRealTests": 90,
    "ProgressRealTests": 86, "FfmpegSkillContractTests": 81, "PriorityAToolsRealTests": 80,
    "TranscriptChaptersRealTests": 78, "VideoEditingRealTests": 75, "DocumentVerifyRealTests": 68,
    "FreezeReverseRealTests": 65, "IngestOffloadRealTests": 61, "NoAudioSourceTests": 59, "RetakesRealTests": 59,
    "TakeCrossfadeRealTests": 56, "CropProposalRealTests": 55, "MultiSourceSyncRealTests": 52,
    "YoutubePassRealTests": 52, "CameraSwitchRealTests": 49, "ImagePrepareRealTests": 47,
    "FollowRecordingRealTests": 43, "FaceRedactionRealTests": 40, "SlideSyncRealTests": 39, "SpeakerIdsRealTests": 39,
    "SoundDesignBgmRealTests": 38, "DubbingRealTests": 37, "TimelineExportRealTests": 37,
    "ConcatWholeFramesRealTests": 34, "MicrophonesRealTests": 34, "EditViewRealTests": 32,
    "ThumbnailDocumentRealTests": 30, "BeatGridRealTests": 26, "RemotionRealTests": 25, "IngestFetchRealTests": 24,
    "DiarizationRealTests": 23, "TranscriptionRealTests": 20, "MixAtRealTests": 6, "EmphasisRealTests": 1,
    "ProductionContextRealTests": 1, "ProductionDecisionEngineRealTests": 1, "PublishRealTests": 1,
    "SpeechToPlanRealTests": 1,
}
DEFAULT_SECONDS = 60
# What shard 1 runs besides its classes (the small real-Skill suites at the end of integration.yml, npm ci included): 5 to 6 minutes
# in the same run. Counted as load it already has.
SHARD_1_EXTRA_SECONDS = 330


def discover() -> dict:
    """{class name: [test id, ...]} for every test the loader finds in the module."""
    classes: dict = {}
    stack = [unittest.defaultTestLoader.loadTestsFromName(MODULE)]
    while stack:
        item = stack.pop()
        if isinstance(item, unittest.TestSuite):
            stack.extend(item)
            continue
        if type(item).__module__ != MODULE:   # unittest's stand-in for a module that failed to import
            raise SystemExit(f"could not load {MODULE}: {item.id()}")
        classes.setdefault(type(item).__name__, []).append(item.id())
    if not classes:
        raise SystemExit(f"no tests found in {MODULE}")
    return {name: sorted(ids) for name, ids in sorted(classes.items())}


def split(names, shards: int) -> list:
    """Heaviest class first into the least loaded shard so far; shard 1 starts with SHARD_1_EXTRA_SECONDS."""
    weight = lambda n: SECONDS.get(n, DEFAULT_SECONDS)   # noqa: E731
    bins = [[] for _ in range(shards)]
    load = [SHARD_1_EXTRA_SECONDS if shards > 1 else 0] + [0] * (shards - 1)
    for name in sorted(names, key=lambda n: (-weight(n), n)):
        i = min(range(shards), key=lambda i: load[i])
        bins[i].append(name)
        load[i] += weight(name)
    return [sorted(b) for b in bins]


def verify(classes: dict, bins: list) -> None:
    """Every discovered test id is in exactly one shard, and no shard is empty."""
    wanted = sorted(i for ids in classes.values() for i in ids)
    got = sorted(i for b in bins for name in b for i in classes[name])
    problems = []
    if got != wanted:
        problems.append(f"shards cover {len(got)} test ids ({len(set(got))} distinct), the module has {len(wanted)}")
    for name in classes:
        holders = [n for n, b in enumerate(bins, 1) if name in b]
        if len(holders) != 1:
            problems.append(f"{name} is in shards {holders}, expected exactly one")
    problems += [f"shard {n} is empty" for n, b in enumerate(bins, 1) if not b]
    if problems:
        raise SystemExit("integration shard check failed:\n  " + "\n  ".join(problems))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--of", type=int, required=True, help="number of shards")
    ap.add_argument("--shard", type=int, help="shard to run, 1..OF")
    ap.add_argument("--check", action="store_true", help="print and verify the split, run nothing")
    args = ap.parse_args(argv)
    if args.of < 1 or (not args.check and not (args.shard and 1 <= args.shard <= args.of)):
        ap.error("--shard must be within 1..--of (or pass --check)")
    classes = discover()
    bins = split(classes, args.of)
    verify(classes, bins)
    for n, b in enumerate(bins, 1):
        tests = sum(len(classes[c]) for c in b)
        secs = sum(SECONDS.get(c, DEFAULT_SECONDS) for c in b)
        print(f"shard {n}/{args.of}: {len(b)} classes, {tests} tests, ~{secs}s: {' '.join(b)}")
    unknown = sorted(set(classes) - set(SECONDS))
    if unknown:
        print(f"no measured duration (balanced as {DEFAULT_SECONDS}s each): {' '.join(unknown)}")
    print(f"total: {len(classes)} classes, {sum(map(len, classes.values()))} tests, each in exactly one shard", flush=True)
    if args.check:
        return
    unittest.main(module=None, argv=["unittest", "-v"] + [f"{MODULE}.{c}" for c in bins[args.shard - 1]])


if __name__ == "__main__":
    main()
