"""Run SDXLAutoBreak of each code version on real prompts with ComfyUI's SDXL tokenizer.

Run from the ComfyUI root with ComfyUI's own Python:

    .venv/bin/python custom_nodes/comfyui-alchemine-pack/docs/experiments/77-autobreak-75-boundary/scripts/compare.py

Inputs are the SDXLAutoBreak outputs that the ShowText node next to it saved in
the workflow of each output jpg (APP15 metadata). The BREAKs SDXLAutoBreak
inserted ("\\n\\nBREAK\\n") are turned back into ",\\n" to get its input.
"""

import glob
import importlib
import json
import os
import struct
import subprocess
import sys
import types
import zlib
from datetime import datetime
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent
PACK_DIR = EXP_DIR.parents[2]
COMFY_DIR = PACK_DIR.parents[1]
DATA = EXP_DIR / "data"

# Code versions to compare: a git ref of the pack, or None for the working tree.
VERSIONS = {"main": "main", "worktree": None}
# Output folders of ComfyUI to read prompts from.
OUTPUT_GLOB = "output/2026-12-20/*.jpg"
INSERTED_BREAK = "\n\nBREAK\n"

sys.path.insert(0, str(COMFY_DIR))
os.chdir(COMFY_DIR)

import folder_paths  # noqa: E402
from comfy.sdxl_clip import SDXLTokenizer  # noqa: E402


class Clip:
    """The part of ComfyUI's CLIP that the nodes use: CLIP.tokenize is
    tokenizer.tokenize_with_weights for SDXL."""

    def __init__(self):
        self.tokenizer = SDXLTokenizer(
            embedding_directory=folder_paths.get_folder_paths("embeddings")
        )

    def tokenize(self, text):
        return self.tokenizer.tokenize_with_weights(text)


def read_meta(path):
    b = open(path, "rb").read()
    i, data = 2, b""
    while i + 4 < len(b) and b[i] == 0xFF and b[i + 1] != 0xDA:
        n = struct.unpack(">H", b[i + 2 : i + 4])[0]
        if b[i + 1] == 0xEF and b[i + 4 : i + 12] == b"ComfyUI\x00":
            data += b[i + 12 : i + 2 + n]
        i += 2 + n
    if not data:
        return None
    m = json.loads(zlib.decompress(data))
    return {k: json.loads(v) if isinstance(v, str) else v for k, v in m.items()}


def extract_inputs():
    cache = DATA / "input" / "inputs.json"
    if cache.exists():
        return json.loads(cache.read_text())
    seen, inputs = set(), []
    for path in sorted(glob.glob(OUTPUT_GLOB)):
        m = read_meta(path)
        if not m or "prompt" not in m or "workflow" not in m:
            continue
        prompt, nodes = m["prompt"], {str(n["id"]): n for n in m["workflow"]["nodes"]}
        for nid, node in prompt.items():
            src = node["inputs"].get("text")
            if not (
                node["class_type"].startswith("ShowText")
                and isinstance(src, list)
                and prompt.get(src[0], {}).get("class_type") == "SDXLAutoBreak"
            ):
                continue
            # ShowText keeps its shown texts as one list: [[text, ...]]
            values = (nodes.get(nid, {}).get("widgets_values") or [[]])[0]
            if not values or not isinstance(values[0], str):
                continue
            text = values[0].replace(INSERTED_BREAK, ",\n")
            if text not in seen:
                seen.add(text)
                inputs.append({"source": path, "text": text})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(inputs, ensure_ascii=False, indent=1))
    return inputs


def load_prompt_module(name, ref):
    root = PACK_DIR
    if ref is not None:
        root = DATA / "cache" / ref
        if not root.exists():
            root.mkdir(parents=True)
            archive = subprocess.run(
                ["git", "-C", str(PACK_DIR), "archive", ref, "nodes"],
                check=True,
                capture_output=True,
            ).stdout
            subprocess.run(["tar", "-x", "-C", str(root)], input=archive, check=True)
    package = types.ModuleType(name)
    package.__path__ = [str(root)]
    sys.modules[name] = package
    return importlib.import_module(f"{name}.nodes.prompt")


def token_count(clip, text):
    """Tokens of every 77 token chunk, without the start, end and pad tokens."""
    g = clip.tokenizer.clip_g
    special = {g.start_token, g.end_token, g.pad_token}
    return sum(
        1
        for chunk in clip.tokenize(text)["g"]
        for tid, _ in chunk
        if not isinstance(tid, int) or tid not in special
    )


def main():
    clip = Clip()
    inputs = extract_inputs()
    modules = {
        v: load_prompt_module(f"alchemine_{v}", ref) for v, ref in VERSIONS.items()
    }

    rows = []
    for item in inputs:
        for segment in item["text"].split("BREAK"):
            if not segment.strip():
                continue
            row = {
                "source": os.path.basename(item["source"]),
                "input": token_count(clip, segment),
            }
            for version, module in modules.items():
                out = module.SDXLAutoBreak.execute(clip=clip, text=segment)[0]
                row[version] = [token_count(clip, s) for s in out.split("BREAK")]
                row[f"{version}_analyzer"] = module.SDXLTokenAnalyzer.execute(
                    clip=clip, text=segment
                )[1]
            rows.append(row)

    out_dir = DATA / "output" / "result" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True)
    (out_dir / "result.json").write_text(json.dumps(rows, indent=1))
    lines = [
        f"inputs {len(inputs)}, segments {len(rows)}, segments over 75 {sum(r['input'] > 75 for r in rows)}"
    ]
    for version in VERSIONS:
        firsts = [r[version][0] for r in rows if r["input"] > 75]
        lines.append(
            f"{version}: split though <= 75 {sum(r['input'] <= 75 and len(r[version]) > 1 for r in rows)}, "
            f"pieces over 75 {sum(n > 75 for r in rows for n in r[version])}, "
            f"first piece of segments over 75 avg {sum(firsts) / max(len(firsts), 1):.2f}, "
            f"analyzer count != real {sum(r[version + '_analyzer'] != str(r['input']) for r in rows)}"
        )
    lines.append(str(out_dir))
    print("\n".join(lines))  # noqa: T201


if __name__ == "__main__":
    main()
