"""The media engine Skill's name as the orchestration prints it in what it tells a person (ADR-162). Engine names stay in skills/ and tools/
(tests/test_unit.py::test_no_engine_leakage_in_orchestration), so agent/ modules import the name from here."""
ENGINE = "ffmpeg-skill"
