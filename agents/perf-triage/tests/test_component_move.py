"""The rules for when a run moves a bug, on real component histories.

Fixtures are each bug's product/component changes from Bugzilla, with people's
addresses replaced: ``reporter@`` is the bug's creator, ``personN@`` anyone else.
"""

import json
from pathlib import Path

from hackbot_agents.perf_triage.preflight import component_move, component_moves
from hackbot_agents.perf_triage.triage import ComponentDecision

FIXTURES = Path(__file__).parent / "fixtures" / "history"


def load(bug_id: int) -> tuple[dict, list[dict]]:
    d = json.loads((FIXTURES / f"{bug_id}.json").read_text())
    return d["bug"], d["history"]


def move(name: str, *, verified=True, action="move") -> ComponentDecision:
    return ComponentDecision(
        action=action, name=name, basis="profile", verified=verified
    )


FILED = {"product": "Core", "component": "Performance: General", "creator": "r@x"}


def test_moves_reconstructed_from_current_fields():
    bug, history = load(1963578)
    assert [(b, a) for _, b, a in component_moves(bug, history)] == [
        ("Firefox :: Untriaged", "Core :: Performance: General"),
        ("Core :: Performance: General", "Core :: Performance: Responsiveness"),
        ("Core :: Performance: Responsiveness", "Core :: JavaScript Engine"),
        ("Core :: JavaScript Engine", "Core :: Performance: Responsiveness"),
    ]


def test_1963578_today_is_not_moved_back_to_js_engine():
    bug, history = load(1963578)
    assert component_move(bug, history, move("Core :: JavaScript Engine")) is None


def test_never_moves_back_to_a_component_it_left():
    # Only rule 1 applies: the reporter moved it out, so rule 2 does not.
    history = [
        {
            "who": "r@x",
            "changes": [
                {
                    "field_name": "component",
                    "removed": "Layout",
                    "added": "Performance: General",
                }
            ],
        }
    ]
    assert component_move(FILED, history, move("Core :: Layout")) is None


def test_routing_into_perf_is_not_a_placement():
    # Triage moving a bug from Untriaged into a Performance component only sends
    # it to the perf team; the bug is still movable.
    history = [
        {
            "who": "triage@x",
            "changes": [
                {"field_name": "product", "removed": "Firefox", "added": "Core"},
                {
                    "field_name": "component",
                    "removed": "Untriaged",
                    "added": "Performance: General",
                },
            ],
        }
    ]
    assert component_move(FILED, history, move("Core :: Layout")) == "Layout"


def test_a_person_placing_it_blocks_moves():
    bug, history = load(1933102)  # moved to Firefox :: Installer by a person
    assert component_move(bug, history, move("Firefox :: Shell Integration")) is None


def test_reporter_moving_it_is_not_a_placement():
    bug = {"product": "Core", "component": "Graphics", "creator": "r@x"}
    history = [
        {
            "who": "r@x",
            "changes": [
                {
                    "field_name": "component",
                    "removed": "Performance",
                    "added": "Graphics",
                }
            ],
        }
    ]
    assert component_move(bug, history, move("Core :: Layout")) == "Layout"


def test_unfetched_history_never_moves():
    assert component_move(FILED, None, move("Core :: Layout")) is None


def test_unverified_or_keep_never_moves():
    assert component_move(FILED, [], move("Core :: Layout", verified=False)) is None
    assert (
        component_move(FILED, [], move("Core :: Performance: General", action="keep"))
        is None
    )


def test_other_product_is_left_as_a_suggestion():
    assert component_move(FILED, [], move("Toolkit :: Password Manager")) is None


def test_already_there_is_not_a_move():
    assert component_move(FILED, [], move("Core :: Performance: General")) is None


def test_routing_through_a_general_component_is_not_a_placement():
    # 2061533: Untriaged -> Firefox :: General -> Firefox :: Performance ->
    # Core :: Performance: General, all incoming-bug routing.
    bug, history = load(2061533)
    assert component_move(bug, history, move("Core :: Layout")) == "Layout"
