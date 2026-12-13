import json

from awc.coach.policy import Policy, PolicyV1, PolicyV2


def test_policy_priorities():
    p = Policy(good_every=3)
    d = p.decide(risk=0.8, form_mistake=2, form_prob=0.9)
    assert d.type == "stop"
    p2 = Policy(good_every=3)
    d = p2.decide(risk=0.5, form_mistake=2, form_prob=0.9)
    assert d.type == "slow"
    p3 = Policy(good_every=3)
    d = p3.decide(risk=0.1, form_mistake=2, form_prob=0.9)
    assert d.type == "form"
    assert d.message


def test_policy_debounce():
    p = Policy(good_every=1)
    a = p.decide(risk=0.8)
    b = p.decide(risk=0.8)
    assert a.type == "stop"
    assert b.type == "none"  # same message suppressed


def test_policy_v2_gating_hysteresis_cooldown(tmp_path):
    selected = {
        "thresholds": {"stop": 0.7, "slow": 0.4},
        "horizon": 2,
        "label_rule": "label_v2_persist_20_15",
    }
    path = tmp_path / "m3v2_selected.json"
    path.write_text(json.dumps(selected), encoding="utf-8")
    p = PolicyV2(selected_path=path, good_every=99)

    # no fatigue cue at reps 0–2
    for r in (0, 1, 2):
        d = p.decide(risk=0.95, rep_idx=r)
        assert d.type == "none", r

    # one high risk alone does not stop (needs 2 in a row)
    d = p.decide(risk=0.95, rep_idx=3)
    assert d.type == "slow"  # slow fires on single; stop needs streak
    # a second rep over the stop threshold right after: Stop is never held back by the cooldown
    d = p.decide(risk=0.95, rep_idx=4)
    assert d.type == "stop"

    # cooldown still holds back a repeated Slow down
    pc = PolicyV2(selected_path=path, good_every=99)
    assert pc.decide(risk=0.5, rep_idx=3).type == "slow"   # 0.4 <= risk < 0.7
    assert pc.decide(risk=0.5, rep_idx=4).type == "none"   # cooldown

    p2 = PolicyV2(selected_path=path, good_every=99)
    p2.decide(risk=0.95, rep_idx=3)  # slow + cooldown
    p2.decide(risk=0.0, rep_idx=4)   # cooldown tick
    p2.decide(risk=0.0, rep_idx=5)
    a = p2.decide(risk=0.95, rep_idx=6)
    b = p2.decide(risk=0.95, rep_idx=7)
    # after cooldown clear, first high → slow; to test stop, avoid slow by using only stop streak
    p3 = PolicyV2(selected={"thresholds": {"stop": 0.5, "slow": 0.9}}, good_every=99)
    assert p3.decide(risk=0.8, rep_idx=3).type == "none"  # streak 1
    assert p3.decide(risk=0.8, rep_idx=4).type == "stop"  # streak 2
    # thresholds loaded from JSON
    assert p.stop_thresh == 0.7 and p.slow_thresh == 0.4
    assert isinstance(PolicyV1(), PolicyV1)
