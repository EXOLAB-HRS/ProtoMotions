"""Run asset provenance: hash the composed USD layer stack, not only the root layer (v42 candidate, 2026-12-08).

integration.py recorded sha256(root .usda) as robot_config._human_model_asset_sha256. The v3.5 root layer is a thin
overlay (subLayers v3.5 -> v3.1 -> v2), so changing a lower layer (the 12-06 heel fix, the 12-08 sphere-foot candidate,
both in human_model_v2.usda) left the recorded SHA unchanged. layer_stack() follows every asset path authored in a
.usda layer (subLayers, references, payloads: any @path@), depth first, strongest layer first, each file once;
stack_sha256() hashes "authored path + file sha256" per layer in that order, so it changes when any layer's bytes or
the stack's composition change, and does not depend on where the repository is checked out.

Selected by robot_config.human_model_asset_sha_mode or env HC_ASSET_SHA_MODE: "root" (default, old value) or "stack".
Binary layers (.usd / .usdc) are hashed but not followed; asset paths in them are not seen.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

_ASSET = re.compile(r"@([^@\s]+)@")
_LAYER_SUFFIXES = (".usda", ".usd", ".usdc", ".usdz")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strip_comments(text: str) -> str:
    """Drop '#' comments outside strings (USDA comments; '#usda 1.0' header included)."""
    out = []
    for line in text.splitlines():
        quoted, cut = None, len(line)
        for i, ch in enumerate(line):
            if quoted:
                if ch == quoted:
                    quoted = None
            elif ch in "\"'":
                quoted = ch
            elif ch == "#":
                cut = i
                break
        out.append(line[:cut])
    return "\n".join(out)


def layer_stack(root) -> list[tuple[str, Path, str]]:
    """[(authored path, resolved path, sha256)] of the root layer and every layer it pulls in, depth first."""
    root = Path(root).resolve()
    seen, out = set(), []

    def visit(authored: str, path: Path):
        path = path.resolve()
        if path in seen:
            return
        if not path.is_file():
            raise FileNotFoundError(f"USD layer {authored} -> {path} does not exist")
        seen.add(path)
        out.append((authored, path, _sha(path)))
        if path.suffix != ".usda":
            return
        for ref in _ASSET.findall(_strip_comments(path.read_text())):
            if ref.lower().endswith(_LAYER_SUFFIXES):
                visit(ref, (path.parent / ref) if not os.path.isabs(ref) else Path(ref))

    visit(root.name, root)
    return out


def stack_sha256(root) -> tuple[str, list[tuple[str, str]]]:
    """(sha256 over the composed stack, [(authored path, layer sha256)])."""
    layers = layer_stack(root)
    h = hashlib.sha256()
    for authored, _, sha in layers:
        h.update(f"{authored}\0{sha}\n".encode())
    return h.hexdigest(), [(a, s) for a, _, s in layers]


def asset_sha_mode(robot_config) -> str:
    mode = getattr(robot_config, "human_model_asset_sha_mode", None) or os.environ.get("HC_ASSET_SHA_MODE", "root")
    if mode not in ("root", "stack"):
        raise ValueError(f"human_model_asset_sha_mode / HC_ASSET_SHA_MODE must be 'root' or 'stack', not {mode!r}")
    return mode


def record_asset_provenance(backend, robot_config, usd) -> None:
    """Set backend._human_model_asset_sha256 (root file in mode 'root', as before; layer stack in mode 'stack').
    Mode 'stack' also sets _human_model_asset_sha_mode and _human_model_asset_layers. If
    robot_config.human_model_expected_usd is set (v42 recipe placeholder for the human_model_v4.2 asset), the loaded
    root layer must be that file or have the same layer-stack hash, else ValueError."""
    usd = Path(usd)
    mode = asset_sha_mode(robot_config)
    if mode == "root":
        backend._human_model_asset_sha256 = _sha(usd)
    else:
        digest, layers = stack_sha256(usd)
        backend._human_model_asset_sha256 = digest
        backend._human_model_asset_sha_mode = "stack"
        backend._human_model_asset_layers = layers
    expected = getattr(robot_config, "human_model_expected_usd", None)
    if expected:
        expected = Path(expected)
        if expected.resolve() != usd.resolve() and stack_sha256(expected)[0] != stack_sha256(usd)[0]:
            raise ValueError(f"human model asset: the run expects {expected} (human_model_expected_usd), "
                             f"the plant loads {usd} with a different layer stack")
