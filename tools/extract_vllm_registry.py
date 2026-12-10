#!/usr/bin/env python3
"""Extract vLLM Model Registry metadata for deployment preflight.

Inside the inference image this imports vLLM and calls
ModelRegistry.get_supported_archs(). Text-generation, pooling, and
multimodal flags come from the registration tables that feed that
registry. is_text_generation_model(), is_pooling_model(),
is_multimodal_model(), and inspect_model_cls() need a loaded model
config, so they are not called once per architecture.

Without a vLLM install, pass the registry module source:

    python3 tools/extract_vllm_registry.py \
      --image ghcr.io/llm-d/llm-d-cuda:v0.9.0 \
      --vllm-version 0.26.0 \
      --registry-source vllm/model_executor/models/registry.py \
      -o runtime/vllm/llm-d-cuda-v0.9.0.json
"""

import argparse
import ast
import json
import re
import sys
from pathlib import Path

TABLES = {
    "_TEXT_GENERATION_MODELS": "text",
    "_EMBEDDING_MODELS": "pooling",
    "_LATE_INTERACTION_MODELS": "pooling",
    "_REWARD_MODELS": "pooling",
    "_TOKEN_CLASSIFICATION_MODELS": "pooling",
    "_SEQUENCE_CLASSIFICATION_MODELS": "pooling",
    "_MULTIMODAL_MODELS": "multimodal",
    "_SPECULATIVE_DECODING_MODELS": "text",
    "_TRANSFORMERS_SUPPORTED_MODELS": "transformers",
    "_TRANSFORMERS_BACKEND_MODELS": "transformers",
}


def blank():
    return {"textGeneration": False, "pooling": False, "multimodal": False}


def apply_kind(item, kind, arch):
    if kind == "text":
        item["textGeneration"] = True
    elif kind == "pooling":
        item["pooling"] = True
    elif kind == "multimodal":
        item["multimodal"] = True
        item["textGeneration"] = True
    elif "Embedding" in arch or "Classification" in arch:
        item["pooling"] = True
    else:
        item["textGeneration"] = True


def flags_from_groups(groups):
    flags = {}
    for table, kind in TABLES.items():
        for arch in groups.get(table, {}):
            item = flags.setdefault(arch, blank())
            apply_kind(item, kind, arch)
    return flags


def literal_dict(node):
    if not isinstance(node, ast.Dict):
        return None
    parsed = {}
    for key, value in zip(node.keys, node.values):
        if key is None or not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            continue
        if isinstance(value, ast.Constant):
            parsed[key.value] = value.value
        else:
            parsed[key.value] = True
    return parsed


def scan_assignments(text):
    groups = {}
    removed = {}
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        matched = re.match(r"^(_[A-Z0-9_]+) = \{$", lines[index])
        if not matched:
            index += 1
            continue
        name = matched.group(1)
        index += 1
        body = []
        while index < len(lines) and lines[index] != "}":
            body.append(lines[index])
            index += 1
        block = "\n".join(body)
        keys = re.findall(r'^\s*"([^"]+)"\s*:', block, re.MULTILINE)
        if name == "_PREVIOUSLY_SUPPORTED_MODELS":
            removed = dict(re.findall(r'^\s*"([^"]+)"\s*:\s*"([^"]*)"', block, re.MULTILINE))
        elif name in TABLES:
            groups[name] = {key: True for key in keys}
    return groups, removed


def from_source(path):
    text = Path(path).read_text()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    groups = {}
    removed = {}
    if tree is not None:
        for node in tree.body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            parsed = literal_dict(node.value)
            if parsed is None:
                continue
            if target.id in TABLES:
                groups[target.id] = parsed
            elif target.id == "_PREVIOUSLY_SUPPORTED_MODELS":
                removed = {key: value for key, value in parsed.items() if isinstance(value, str)}
    if "_TEXT_GENERATION_MODELS" not in groups:
        groups, removed = scan_assignments(text)
    if "_TEXT_GENERATION_MODELS" not in groups:
        raise SystemExit(f"{path} has no _TEXT_GENERATION_MODELS table")
    return flags_from_groups(groups), removed, "registry-tables"


def from_installed_vllm():
    import vllm
    from vllm.model_executor.models import registry as registry_module
    from vllm.model_executor.models.registry import ModelRegistry

    groups = {}
    for name in TABLES:
        value = getattr(registry_module, name, None)
        if isinstance(value, dict):
            groups[name] = value
    flags = flags_from_groups(groups)
    for arch in ModelRegistry.get_supported_archs():
        item = flags.setdefault(arch, blank())
        if not any(item.values()):
            item["textGeneration"] = True
    removed = {}
    previous = getattr(registry_module, "_PREVIOUSLY_SUPPORTED_MODELS", {})
    if isinstance(previous, dict):
        removed = {str(key): str(value) for key, value in previous.items()}
    return flags, removed, vllm.__version__, "vllm-api"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--vllm-version", default="")
    parser.add_argument("--registry-source")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()
    if args.registry_source:
        flags, removed, generator = from_source(args.registry_source)
        version = args.vllm_version
        if not version:
            raise SystemExit("--vllm-version is required with --registry-source")
    else:
        flags, removed, version, generator = from_installed_vllm()
        if args.vllm_version:
            version = args.vllm_version
    document = {
        "image": args.image,
        "vllmVersion": version,
        "generator": generator,
        "architectures": dict(sorted(flags.items())),
        "removed": dict(sorted(removed.items())),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(flags)} architectures to {destination}", file=sys.stderr)


if __name__ == "__main__":
    main()
