# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve GLM-5.3 tokenizer and annotated chat template assets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ignition.preparation.frontend import (
    annotated_template_asset,
    downloaded_template_asset,
    prepare_frontend as _prepare_frontend,
)

GLM53_ASSETS = Path(__file__).resolve().parent.parent / "glm53" / "assets"
CALIBRATED_TEMPLATE_SHA256 = "34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891"


def chat_template_asset(snapshot: str | Path, *, cache_dir=None) -> dict:
    template_path = Path(snapshot) / "chat_template.jinja"
    if not template_path.is_file():
        return downloaded_template_asset(GLM53_ASSETS / "chat_template.zai.patch.json", cache_dir=cache_dir)
    source = template_path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest == CALIBRATED_TEMPLATE_SHA256:
        return downloaded_template_asset(GLM53_ASSETS / "chat_template.zai.patch.json", cache_dir=cache_dir)
    for patch_path in sorted(GLM53_ASSETS.glob("chat_template*.patch.json")):
        if json.loads(patch_path.read_text())["source_sha256"] == digest:
            return annotated_template_asset(source, patch_path)
    return annotated_template_asset(source, GLM53_ASSETS / "chat_template.patch.json")


def runtime_assets(snapshot: str | Path, *, chat_template: dict | None = None, cache_dir=None) -> dict:
    root = Path(snapshot)
    return {
        "tokenizer": {"path": str(root / "tokenizer.json")},
        "chat_template": chat_template_asset(root, cache_dir=cache_dir) if chat_template is None else chat_template,
    }


def prepare_frontend(snapshot: str | Path, *, eos_token_ids) -> dict:
    return _prepare_frontend(Path(snapshot), eos_token_ids=eos_token_ids)
