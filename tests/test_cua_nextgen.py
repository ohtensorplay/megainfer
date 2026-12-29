# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for next-generation CUA 2.0 SSOT contracts & serving runtime."""

from __future__ import annotations

import subprocess
import sys

import pytest

from mega_spec.cua import (
    CUAAction,
    CUAActionSpaceSpec,
    CUAConfigError,
    CUADeploymentVerificationBundle,
    CUAGoldenSample,
    CUASafetyPolicy,
    CUAToolProfile,
    CoordinateSpaceSpec,
    ScreenGeometry,
    parse_cua_actions,
    smart_resize_dimensions,
)
from megainfer_recipes.cua.runtime import (
    CUAActionPacket,
    CUAFrameCodec,
    CUARuntimeConfig,
    CUARuntimeSession,
    CUAStreamError,
    VisualContextWindow,
)


def test_cua_contracts_import_without_tensorplay_or_gui_deps() -> None:
    code = (
        "import sys; "
        "import mega_spec.cua as c; "
        "assert 'tensorplay' not in sys.modules; "
        "assert 'fastapi' not in sys.modules; "
        "assert 'pyautogui' not in sys.modules; "
        "assert 'playwright' not in sys.modules; "
        "spec = c.CoordinateSpaceSpec(); "
        "assert len(spec.digest()) == 64"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_coordinate_space_roundtrip_and_smart_resize_check() -> None:
    screen = ScreenGeometry(width=1920, height=1080, smart_resize_factor=28)
    h_bar, w_bar = smart_resize_dimensions(1080, 1920, factor=28)
    assert h_bar % 28 == 0 and w_bar % 28 == 0
    assert screen.smart_resized_hw() == (h_bar, w_bar)

    norm1000 = CoordinateSpaceSpec(mode="normalized_1000", screen=screen)
    smart_px = CoordinateSpaceSpec(mode="smart_resized_pixels", screen=screen)
    native = CoordinateSpaceSpec(mode="native_pixels", screen=screen)

    # Midpoint maps cleanly across all spaces
    px, py = norm1000.to_native_xy(500.0, 500.0)
    assert abs(px - 960) <= 1 and abs(py - 540) <= 1

    sx, sy = norm1000.convert_point(500.0, 250.0, smart_px)
    back_x, back_y = smart_px.convert_point(sx, sy, norm1000)
    assert abs(back_x - 500.0) < 1e-6 and abs(back_y - 250.0) < 1e-6

    nx, ny = norm1000.convert_point(250.0, 750.0, native)
    assert abs(nx - 480.0) < 1e-6 and abs(ny - 810.0) < 1e-6

    # Digest tamper detection
    payload = norm1000.to_dict()
    assert CoordinateSpaceSpec.from_dict(payload) == norm1000
    tampered = dict(payload)
    tampered["mode"] = "normalized_unit"
    with pytest.raises(CUAConfigError, match="digest mismatch"):
        CoordinateSpaceSpec.from_dict(tampered)


def test_multi_dialect_action_parser() -> None:
    # 1. UI-TARS thought + click + <point> tag
    uitars_out = "Thought: Open settings menu\nAction: click(start_box='<point>500 250</point>')"
    acts = parse_cua_actions(uitars_out)
    assert len(acts) == 1
    assert acts[0].kind == "click"
    assert acts[0].x == 500.0 and acts[0].y == 250.0
    assert "settings" in acts[0].thought

    # 2. Anthropic computer tool JSON
    anth_out = (
        '```json\n{"name": "computer", "arguments": '
        '{"action": "left_click_drag", "start_coordinate": [100, 200], "end_coordinate": [400, 500]}}\n```'
    )
    acts2 = parse_cua_actions(anth_out)
    assert len(acts2) == 1
    assert acts2[0].kind == "drag"
    assert (acts2[0].x, acts2[0].y, acts2[0].end_x, acts2[0].end_y) == (100.0, 200.0, 400.0, 500.0)

    # 3. Hybrid Agent-S3 bash escape
    bash_out = '{"kind": "exec_bash", "command": "ls -la /workspace"}'
    acts3 = parse_cua_actions(bash_out)
    assert acts3[0].kind == "exec_bash" and acts3[0].command == "ls -la /workspace"

    # 4. Scroll direction expansion
    scroll_out = "Action: scroll(start_box='(500,500)', direction='down', amount=3)"
    acts4 = parse_cua_actions(scroll_out)
    assert acts4[0].kind == "scroll" and acts4[0].delta_y == -3.0


def test_safety_policy_and_verification_bundle() -> None:
    coord = CoordinateSpaceSpec(mode="normalized_1000", screen=ScreenGeometry(1000, 1000))
    profile = CUAToolProfile.default_for("hybrid_code")
    policy = CUASafetyPolicy(
        allowed_domains=("docs.tensorplay.cn", "example.com"),
        blocked_domains=("evil.example.com",),
        protected_regions_unit=((0.0, 0.0, 0.1, 0.1),),
    )

    ok, _ = policy.check_action(
        CUAAction(kind="click", x=500.0, y=500.0), coord_spec=coord, profile=profile
    )
    assert ok

    # Protected UI region blocked
    ok, reason = policy.check_action(
        CUAAction(kind="click", x=20.0, y=20.0), coord_spec=coord, profile=profile
    )
    assert not ok and "protected UI region" in reason

    # Destructive bash blocked
    ok, reason = policy.check_action(
        CUAAction(kind="exec_bash", command="rm -rf /"), coord_spec=coord, profile=profile
    )
    assert not ok and "blocked safety pattern" in reason

    # Blocked domain & unallowed domain rejected
    ok, _ = policy.check_action(
        CUAAction(kind="open_url", url="https://evil.example.com/pwn"), profile=profile
    )
    assert not ok
    ok, _ = policy.check_action(
        CUAAction(kind="open_url", url="https://docs.tensorplay.cn/guide"), profile=profile
    )
    assert ok

    # gui_only profile rejects exec_bash
    gui_only = CUAToolProfile.default_for("gui_only")
    ok, reason = policy.check_action(
        CUAAction(kind="exec_bash", command="echo hi"), profile=gui_only
    )
    assert not ok and "disallowed by profile" in reason

    # Verification bundle tamper check + golden verification
    bundle = CUADeploymentVerificationBundle(
        model_type="qwen3_vl",
        platform="linux",
        parameter_digest="a" * 64,
        coord_spec=coord,
        tool_profile=profile,
        safety_policy=policy,
        golden_samples=(
            CUAGoldenSample(
                sample_id="click_center",
                raw_model_output="Action: click(start_box='(500,500)')",
                expected_kind="click",
                expected_native_xy=(500, 500),
                max_pixel_err=1,
            ),
        ),
    )
    ok, failures = bundle.verify_bundle()
    assert ok and not failures
    raw = bundle.to_dict()
    assert CUADeploymentVerificationBundle.from_dict(raw).digest() == bundle.digest()


def test_visual_context_window_runtime_session_and_frame_codec() -> None:
    screen = ScreenGeometry(width=1280, height=720)
    win = VisualContextWindow(max_active_frames=3, pin_initial_frame=True)

    f0 = win.ingest(screen=screen, raw_bytes=b"frame0")
    f1 = win.ingest(screen=screen, raw_bytes=b"frame1")
    f2 = win.ingest(screen=screen, raw_bytes=b"frame1")  # unchanged duplicate
    assert f2.screen_unchanged is True
    assert win.cache_hits == 1 and win.unchanged_streak == 1

    win.ingest(screen=screen, raw_bytes=b"frame3")
    win.ingest(screen=screen, raw_bytes=b"frame4")
    # Turn 0 stays pinned, middle frames evicted, total active == 3
    active = win.active_frames()
    assert len(active) == 3
    assert active[0].content_hash == f0.content_hash
    assert win.evicted_count() == 2
    assert f1.turn == 1

    # Session decode + coordinate projection + binary MGCU codec roundtrip
    action_space = CUAActionSpaceSpec(
        platform="linux",
        coord_spec=CoordinateSpaceSpec(mode="normalized_1000", screen=screen),
        tool_profile=CUAToolProfile.default_for("hybrid_code"),
    )
    session = CUARuntimeSession(
        "sess-cua-1",
        action_space=action_space,
        config=CUARuntimeConfig(max_active_frames=3, project_to_native_pixels=True),
        policy_version=7,
    )
    session.ingest_observation(raw_bytes=b"initial-desktop")
    pkt, errs = session.decode_and_guard_actions(
        "Thought: click ok\nAction: click(start_box='(500,500)')",
        expected_safety_epoch=0,
    )
    assert not errs and pkt is not None
    assert pkt.policy_version == 7
    assert pkt.actions[0].x == 640.0 and pkt.actions[0].y == 360.0

    encoded = CUAFrameCodec.encode(pkt)
    decoded = CUAFrameCodec.decode(encoded)
    assert decoded == pkt

    with pytest.raises(CUAStreamError, match="magic"):
        CUAFrameCodec.decode(b"BAD!" + encoded[4:])

    # Safety epoch bump invalidates stale in-flight requests
    new_epoch = session.bump_safety_epoch()
    assert new_epoch == 1
    stale_pkt, stale_errs = session.decode_and_guard_actions(
        "Action: wait(duration_ms=100)", expected_safety_epoch=0
    )
    assert stale_pkt is None and "stale safety_epoch" in stale_errs[0]
