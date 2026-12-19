from hackbot_agents.test_plan_generator.agent import add_build, build_label

BUILD = {
    "channel": "beta",
    "version": "163.0b6",
    "build_id": "20261218090400",
    "repository": "https://hg.mozilla.org/releases/mozilla-beta",
    "revision": "78513a6780623ce2ca9e7611e15fec6e2c5d9368",
}


def test_build_label_names_each_channel():
    assert build_label({"channel": "nightly", "version": "164.0a1"}) == (
        "Firefox Nightly 164.0a1"
    )
    assert build_label({"channel": "beta", "version": "163.0b6"}) == (
        "Firefox Beta 163.0b6"
    )
    assert build_label({"channel": "release", "version": "162.0.1"}) == (
        "Firefox 162.0.1"
    )
    assert build_label({"channel": "esr", "version": "153.9.0esr"}) == (
        "Firefox ESR 153.9.0esr"
    )


def test_add_build_names_the_testrail_run_after_the_build():
    action = {"params": {"feature": "Reader View", "summary": "All passed."}}

    add_build(BUILD)(action)

    params = action["params"]
    assert params["build"] == BUILD
    assert params["summary"] == "All passed."
    assert params["run_name"].startswith(
        "[Hackbot] Run Results - Firefox Beta 163.0b6 - "
    )
    assert params["run_description"] == (
        "Tested on Firefox Beta 163.0b6\n"
        "Build ID: 20261218090400\n"
        "Revision: https://hg.mozilla.org/releases/mozilla-beta/rev/"
        "78513a6780623ce2ca9e7611e15fec6e2c5d9368\n\n"
        "All passed."
    )


def test_add_build_without_build_details_or_summary():
    action = {"params": {"feature": "Reader View"}}

    add_build({"channel": "nightly", "version": "164.0a1"})(action)

    assert action["params"]["run_description"] == "Tested on Firefox Nightly 164.0a1"
