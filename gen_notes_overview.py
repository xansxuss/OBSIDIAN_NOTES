#!/usr/bin/env python3
"""產生 notes_manifest.jsonl(結構化清單)與 notes_overview.md(精簡總覽)。

取代手動維護的 note_list.txt:每次筆記增刪後重跑即可,不用手動同步。

用法:
    python gen_notes_overview.py
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".git", ".obsidian", ".trash", "__pycache__", ".venv", "venv", ".claude", ".claudian"}
OFFICIAL_MARKERS = (
    "cuDNN/v",
    "cuDNN/latest",
    "DeepStream/v",
    "GPUDirect_Storage/v",
    "VideoCodecSDK/v",
)
KNOWN_EXTS = {
    ".md", ".pdf", ".py", ".cpp", ".c", ".h", ".hpp",
    ".png", ".jpg", ".jpeg", ".html", ".txt", ".json", ".jsonl",
}


def is_official_dump(rel_path_str: str) -> bool:
    """判斷是否屬於大量拆解的官方文件或 PDF 目錄。"""
    return any(marker in rel_path_str for marker in OFFICIAL_MARKERS)


def has_naming_issue(path: Path) -> bool:
    """檢查是否有雙重 .md、非預期副檔名或檔名含空白等狀況。"""
    joined_suffixes = "".join(path.suffixes)
    if joined_suffixes.count(".md") > 1:
        return True
    if path.suffix.lower() not in KNOWN_EXTS:
        return True
    if " " in path.name:
        return True
    return False


def generate_reports(root: Path) -> None:
    """產生結構化 JSONL 清單、精簡 Markdown 總覽與命名檢查報告。"""
    entries = []
    dir_file_counts = {}

    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.name in {"notes_manifest.jsonl", "notes_overview.md"}:
            continue

        rel = p.relative_to(root)
        rel_str = rel.as_posix()
        top_dir = rel.parts[0] if len(rel.parts) > 1 else "_root"
        parent_str = rel.parent.as_posix()

        official = is_official_dump(rel_str)
        bad_name = has_naming_issue(p)

        entries.append({
            "path": rel_str,
            "top_dir": top_dir,
            "parent": parent_str,
            "name": p.name,
            "suffix": p.suffix.lower(),
            "is_index": p.name == "_index.md",
            "is_official_dump": official,
            "naming_issue": bad_name,
        })

        dir_file_counts[parent_str] = dir_file_counts.get(parent_str, 0) + 1

    # 1. 輸出 JSONL 供程式或 LLM 檢索
    with (root / "notes_manifest.jsonl").open("w", encoding="utf-8") as f:
        for item in entries:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 2. 輸出精簡總覽(折疊大量官方文件拆解目錄)
    overview_lines = [
        "# 筆記庫精簡總覽",
        "",
        f"- 檔案總數:{len(entries)}",
        f"- 官方拆解文件數:{sum(1 for e in entries if e['is_official_dump'])}",
        f"- 命名需留意檔案數:{sum(1 for e in entries if e['naming_issue'])}",
        "",
        "## 各子目錄檔案統計(折疊官方拆解區)",
        "",
    ]

    printed_official_parents = set()
    for e in entries:
        parent = e["parent"]
        if e["is_official_dump"]:
            if parent not in printed_official_parents:
                printed_official_parents.add(parent)
                cnt = dir_file_counts.get(parent, 0)
                overview_lines.append(f"- `{parent}/`(官方拆解區,共 {cnt} 個檔案)")
            continue

        # 一般筆記只列出非 _index.md 的重要檔案或簡化顯示
        if not e["is_index"]:
            flag = " [命名注意]" if e["naming_issue"] else ""
            overview_lines.append(f"- `{e['path']}`{flag}")

    with (root / "notes_overview.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(overview_lines) + "\n")

    print(f"Done. Indexed {len(entries)} files.")


if __name__ == "__main__":
    generate_reports(ROOT)
