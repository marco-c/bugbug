# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import io
import json
import re
import zipfile

import pytest
import responses

from bugbug import build_platforms
from bugbug.build_platforms import ALL_PLATFORMS, BuildPlatforms

DESKTOP = {"linux", "macosx", "windows"}

# widget/cocoa is only built on macOS, browser/ on desktop, dom/ everywhere; the SSE2 code isn't built
# by the (aarch64) Android build.
BUILT = {
    "macosx": [
        "widget/cocoa/nsCocoaWindow.mm",
        "dom/base/Document.cpp",
        "dom/base/SSE2.cpp",
        "browser/base/content/browser.js",
    ],
    "windows": [
        "widget/windows/nsWindow.cpp",
        "dom/base/Document.cpp",
        "dom/base/SSE2.cpp",
        "browser/base/content/browser.js",
    ],
    "linux": [
        "widget/gtk/nsWindow.cpp",
        "dom/base/Document.cpp",
        "dom/base/SSE2.cpp",
        "browser/base/content/browser.js",
    ],
    "android": ["widget/android/nsWindow.cpp", "dom/base/Document.cpp"],
}
# gtests, which the Android job doesn't build.
for _platform in DESKTOP:
    BUILT[_platform] = BUILT[_platform] + ["dom/media/gtest/TestAudioBuffers.cpp"]
# The files the Android Gradle builds use out of mobile/.
BUILT["gradle"] = ["browser/extensions/webcompat"]


def test_platforms() -> None:
    def platforms(path, built=BUILT):
        return set(BuildPlatforms(built).platforms(path))

    # Listed files.
    assert platforms("widget/cocoa/nsCocoaWindow.mm") == {"macosx"}
    assert platforms("dom/base/Document.cpp") == set(ALL_PLATFORMS)
    assert platforms("browser/base/content/browser.js") == DESKTOP
    # Android tests run on another architecture than the one the files list comes from.
    assert platforms("dom/base/SSE2.cpp") == set(ALL_PLATFORMS)
    # Not listed: by the closest directory with built files.
    assert platforms("widget/cocoa/NewFile.mm") == {"macosx"}
    assert platforms("browser/base/content/test/browser_test.js") == DESKTOP
    assert platforms("widget/README.md") == set(ALL_PLATFORMS)
    assert platforms("README.md") == set(ALL_PLATFORMS)
    # Files of types no build lists (e.g. inputs of code generation) aren't restricted by directory.
    assert platforms("browser/base/content/metrics.yaml") == set(ALL_PLATFORMS)
    # Build files, unlike test manifests, are only read by the builds building their directory.
    assert platforms("widget/cocoa/moz.build") == {"macosx"}
    assert platforms("widget/cocoa/jar.mn") == {"macosx"}
    assert platforms("dom/media/gtest/moz.build") == set(ALL_PLATFORMS)
    # The Android apps' Kotlin, Java and Gradle files, except the HTML parser's Java code (translated to
    # C++).
    assert platforms(
        "mobile/android/fenix/app/src/main/java/org/mozilla/fenix/HomeActivity.kt"
    ) == {"android"}
    assert platforms(
        "mobile/android/geckoview/src/main/java/org/mozilla/gecko/GeckoAppShell.java"
    ) == {"android"}
    assert platforms("mobile/android/fenix/app/build.gradle") == {"android"}
    assert platforms("mobile/android/fenix/app/build.gradle.kts") == {"android"}
    assert platforms("gradle/libs.versions.toml") == {"android"}
    assert platforms("parser/html/javasrc/Tokenizer.java") == set(ALL_PLATFORMS)
    # The desktop browser's files are only built on desktop, the mobile products' only on Android, whatever
    # their type, except YAML files (code generation inputs which might be used by every product, e.g.
    # Glean's gecko_metrics).
    assert platforms("browser/components/newtab/content/Card.jsx") == DESKTOP
    assert platforms("browser/locales/en-US/browser/browser.ftl") == DESKTOP
    assert platforms("browser/components/newtab/test/browser/browser.toml") == DESKTOP
    assert platforms("mobile/android/fenix/app/src/main/res/values/strings.xml") == {
        "android"
    }
    assert platforms("mobile/shared/modules/geckoview/GeckoViewUtils.sys.mjs") == {
        "android"
    }
    assert platforms("mobile/shared/modules/geckoview/metrics.yaml") == set(
        ALL_PLATFORMS
    )
    # With the shared files known, the other YAML files of the products are only used by the products.
    shared = {**BUILT, "shared": ["browser/base/content/metrics.yaml"]}
    assert platforms("browser/base/content/metrics.yaml", shared) == set(ALL_PLATFORMS)
    assert platforms("browser/components/newtab/metrics.yaml", shared) == DESKTOP
    assert platforms("mobile/android/fenix/app/nimbus.fml.yaml", shared) == {"android"}
    assert platforms("toolkit/components/glean/metrics.yaml", shared) == set(
        ALL_PLATFORMS
    )
    # The browser-chrome tests and their harness are only run on desktop.
    assert platforms("toolkit/components/ml/tests/browser/browser_ml.js") == DESKTOP
    assert (
        platforms("toolkit/components/pictureinpicture/tests/browser.toml") == DESKTOP
    )
    assert platforms("dom/base/test/browser_document.js") == DESKTOP
    assert platforms("testing/mochitest/browser-test.js") == DESKTOP
    assert platforms("testing/mochitest/browser-harness.xhtml") == DESKTOP
    # Their support files and helpers can be used by other suites, e.g. BrowserTestUtils by chrome
    # mochitests.
    assert platforms("toolkit/crashreporter/test/browser/head.js") == set(ALL_PLATFORMS)
    assert platforms(
        "testing/mochitest/BrowserTestUtils/BrowserTestUtils.sys.mjs"
    ) == set(ALL_PLATFORMS)
    assert platforms("dom/base/test/mochitest.toml") == set(ALL_PLATFORMS)
    assert platforms(
        "toolkit/components/extensions/schemas/browser_action.json"
    ) == set(ALL_PLATFORMS)
    assert platforms("testing/web-platform/tests/dom/browser_test.html") == set(
        ALL_PLATFORMS
    )
    # Platforms whose files are unknown don't add other products' platforms.
    without_android = {p: f for p, f in BUILT.items() if p != "android"}
    assert platforms("browser/components/newtab/content/Card.jsx", without_android) == (
        DESKTOP
    )
    # The files the Android Gradle builds use are used on Android, although no Android build lists them.
    gradle = {
        **BUILT,
        "gradle": ["browser/extensions/webcompat", "netwerk/dns/names.dat"],
    }
    assert platforms("browser/extensions/webcompat/manifest.json", gradle) == set(
        ALL_PLATFORMS
    )
    assert platforms("netwerk/dns/names.dat", gradle) == set(ALL_PLATFORMS)
    assert (
        platforms("browser/extensions/webcompatible/manifest.json", gradle) == DESKTOP
    )
    assert platforms("widget/cocoa/nsCocoaWindow.mm", gradle) == {"macosx"}
    # If they aren't known, the browser/ files might be used on Android (but the mobile/ ones are still
    # not used on desktop).
    no_gradle = {p: f for p, f in BUILT.items() if p != "gradle"}
    assert platforms("browser/components/newtab/content/Card.jsx", no_gradle) == set(
        ALL_PLATFORMS
    )
    assert platforms(
        "mobile/android/fenix/app/src/main/res/values/strings.xml", no_gradle
    ) == {"android"}
    # The builds' lists are more accurate than the rules.
    listed = {
        **BUILT,
        "android": BUILT["android"] + ["browser/base/content/browser.js"],
    }
    assert platforms("browser/base/content/browser.js", listed) == set(ALL_PLATFORMS)
    # Android runs gtests, although its job doesn't build them.
    assert platforms("dom/media/gtest/TestAudioBuffers.cpp") == set(ALL_PLATFORMS)
    assert platforms("dom/media/gtest/TestNew.cpp") == set(ALL_PLATFORMS)
    # Platforms whose files are unknown (or empty) might build anything.
    without_linux = {p: f for p, f in BUILT.items() if p != "linux"}
    assert platforms("widget/cocoa/nsCocoaWindow.mm", without_linux) == {
        "linux",
        "macosx",
    }
    assert platforms("widget/cocoa/nsCocoaWindow.mm", {**BUILT, "windows": []}) == {
        "macosx",
        "windows",
    }


def test_find_platforms_for_paths() -> None:
    find = BuildPlatforms(BUILT).find_platforms_for_paths
    assert find(["widget/cocoa/nsCocoaWindow.mm"]) == {"macosx"}
    assert find(["widget/cocoa/nsCocoaWindow.mm", "widget/gtk/nsWindow.cpp"]) == {
        "linux",
        "macosx",
    }
    assert find([]) == ALL_PLATFORMS
    # Files which don't affect the tests' results don't count, unless the patch only modifies them.
    assert find(["widget/cocoa/nsCocoaWindow.mm", "tools/@types/lib.gecko.d.ts"]) == {
        "macosx"
    }
    assert find(["widget/cocoa/nsCocoaWindow.mm", "dom/docs/index.md"]) == {"macosx"}
    assert find(["tools/lint/eslint.yml", "docs/index.rst"]) == ALL_PLATFORMS
    # A desktop-only patch.
    assert find(
        ["browser/components/newtab/content/Card.jsx", "widget/gtk/nsWindow.cpp"]
    ) == {"linux", "macosx", "windows"}
    # An Android-only patch.
    assert find(
        ["mobile/android/fenix/app/build.gradle", "gradle/libs.versions.toml"]
    ) == {"android"}


def test_find_gradle_paths() -> None:
    assert build_platforms.find_gradle_paths(
        [
            """def extension = "${gradle.mozconfig.topsrcdir}/browser/extensions/webcompat".toString()
srcDir "${topsrcdir}/widget/android/bindings/"
apply from: "${topsrcdir}/mobile/android/gradle/debug_level.gradle\"""",
            'file("$topsrcdir/netwerk/dns/effective_tld_names.dat")',
        ]
    ) == [
        "browser/extensions/webcompat",
        "netwerk/dns/effective_tld_names.dat",
        "widget/android/bindings",
    ]


def mock_artifacts(files_by_job: dict[str, list[str]]) -> None:
    for job, files in files_by_job.items():
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            for name in files:
                z.writestr(name, b"analysis")
            z.writestr("__GENERATED__/dist/include/generated.h", b"analysis")
        content = data.getvalue()
        url = build_platforms.ARTIFACT_URL.format(
            job=job, artifact="target.mozsearch-index.zip"
        )

        def get_range(request, content=content):
            start, end = map(
                int, re.match(r"bytes=(\d+)-(\d+)", request.headers["Range"]).groups()
            )
            return (206, {}, content[start : end + 1])

        responses.add(
            responses.HEAD, url, headers={"Content-Length": str(len(content))}
        )
        responses.add_callback(responses.GET, url, callback=get_range)
        responses.add(
            responses.GET,
            build_platforms.ARTIFACT_URL.format(job=job, artifact="chrome-map.json"),
            body=json.dumps(
                [
                    {},
                    {},
                    {
                        "dist/bin/browser/browser.js": [f"{job}/browser.js", {}],
                        # Test files installed for a harness aren't built.
                        "_tests/reftest/crashtests": [
                            "widget/cocoa/crashtests/*",
                            None,
                        ],
                    },
                    {},
                ]
            ),
        )


GLEAN_INDEX = """
gecko_metrics = [
    "browser/base/content/metrics.yaml",
    "dom/metrics.yaml",
]
gecko_pings = ["toolkit/components/glean/pings.yaml"]
firefox_desktop_metrics = ["browser/components/newtab/metrics.yaml"]
"""


def test_retrieve_shared_files() -> None:
    responses.add(responses.GET, build_platforms.GLEAN_INDEX_URL, body=GLEAN_INDEX)
    assert build_platforms.retrieve_shared_files() == [
        "browser/base/content/metrics.yaml",
        "dom/metrics.yaml",
        "toolkit/components/glean/pings.yaml",
    ]


def test_retrieve_shared_files_without_lists() -> None:
    # An index which can't be parsed anymore isn't taken as having no shared files.
    responses.add(
        responses.GET, build_platforms.GLEAN_INDEX_URL, body="metrics = load_index()\n"
    )
    with pytest.raises(ValueError):
        build_platforms.retrieve_shared_files()


def test_retrieve_built_files() -> None:
    responses.add(responses.GET, build_platforms.GLEAN_INDEX_URL, body=GLEAN_INDEX)
    mock_artifacts(
        {
            "linux64-searchfox-debug": ["widget/gtk/nsWindow.cpp"],
            "macosx64-searchfox-debug": ["dom/base/SSE2.cpp"],
            "macosx64-aarch64-searchfox-debug": ["widget/cocoa/nsCocoaWindow.mm"],
            "win64-searchfox-debug": ["widget/windows/nsWindow.cpp"],
        }
    )
    # The Android files can't be retrieved.
    responses.add(
        responses.HEAD,
        build_platforms.ARTIFACT_URL.format(
            job="android-aarch64-searchfox-debug",
            artifact="target.mozsearch-index.zip",
        ),
        status=404,
    )

    assert build_platforms.retrieve_built_files() == {
        "linux": ["linux64-searchfox-debug/browser.js", "widget/gtk/nsWindow.cpp"],
        "macosx": [
            "dom/base/SSE2.cpp",
            "macosx64-aarch64-searchfox-debug/browser.js",
            "macosx64-searchfox-debug/browser.js",
            "widget/cocoa/nsCocoaWindow.mm",
        ],
        "windows": ["widget/windows/nsWindow.cpp", "win64-searchfox-debug/browser.js"],
        "shared": [
            "browser/base/content/metrics.yaml",
            "dom/metrics.yaml",
            "toolkit/components/glean/pings.yaml",
        ],
    }
