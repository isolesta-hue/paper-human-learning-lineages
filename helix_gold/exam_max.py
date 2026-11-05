"""D81 (나) -- the "max brain (body settings)" candidates for the sealed exam v2 (2026-10-29; D81_DESIGN.md 1, written before
any development life of these settings). Each is added on top of the exam body's own settings (run_exam.exam_life extra=):
the method layer chooses these knobs for itself in Dami's worlds but does not run in the exam body, so a person chooses
them here -- for the max brain only, never for the learning brain (CLAUDE.md 설-7; HUMAN_SHARE "최대 뇌 전용").
  S1 -- the majority of Dami's own method layer at the end of the base brain's six lives in the bell world and "@sp"
        (D93 (b) FULL, seeds 0-2): lr 0.03 (4 of 6), review 0.75 (4 of 6), cue_pure on (4 of 6), setter on (6 of 6; "random"
        = the self-made recombination practice of finding 71 -- the "+rediscover" knob's value); every other knob on in
        2 of 6 or fewer -> off;
  S2 -- review 1.0 (every earlier session reviewed);
  S3 -- the four picture-word template repairs on (findings 92 / 93, the method layer's REDISCOVER_GLYPH knobs)."""
import hashlib
import json

SETTINGS = {"S1": {"lr": 0.03, "review": 0.75, "cue_pure": True, "setter": "random"},
            "S2": {"review": 1.0},
            "S3": {"cue_kinds": True, "cue_specific": True, "cue_members_vote": True, "cue_pure": True}}


def settings_fp(name):
    """the second fingerprint of a max-brain answer set: the settings' name and values"""
    return hashlib.sha256(json.dumps([name, SETTINGS.get(name)], sort_keys=True).encode()).hexdigest()[:12]
