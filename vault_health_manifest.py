#!/usr/bin/env python3
"""筆記庫自動化健檢與清單產出工具 (Vault Health Check and Manifest Generator)

功能：
1. 完整聚焦於核心工程知識庫目錄，產出結構化清單 (notes_manifest.jsonl)。
2. 自動標記並折疊龐大的官方拆解手冊（如 cuDNN, DeepStream, GPUDirect Storage, VideoCodecSDK 等），
   產出精簡清晰的知識庫全貌總覽 (notes_overview.md)。
3. 全面檢查檔案命名健康狀態，包含：
   - 雙重副檔名（例如 .md.md）
   - 異常副檔名（例如 .mde）
   - 檔名包含空白字元
   - 包含簡體字元（GBK 簡體字型）
   - 包含作業系統敏感字元（例如冒號 :）
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

# 根目錄預設路徑
DEFAULT_ROOT = Path(__file__).resolve().parent

# 使用者指定之 13 大核心工程聚焦資料夾
FOCUS_DIRS = {
    "AI_system",
    "computer_vision",
    "edge_AI",
    "embedded",
    "experiments",
    "failed_idea",
    "foundation",
    "infrastructure",
    "math",
    "processor_architecture",
    "project",
    "streaming_media",
    "systems_intelligence",
}

# 排除掃描的系統與快取目錄
SKIP_DIRS = {
    ".git",
    ".obsidian",
    ".trash",
    "__pycache__",
    ".venv",
    "venv",
    ".gemini",
    ".claude",
}

# 官方手冊逐章拆解或巨量文件特徵路徑（產生總覽時折疊顯示）
OFFICIAL_MARKERS = (
    "cuDNN/v",
    "cuDNN/latest",
    "DeepStream/v",
    "GPUDirect_Storage/v",
    "VideoCodecSDK/v",
    "CMake30天",
)

# 筆記庫常見正常副檔名
KNOWN_EXTS = {
    ".md",
    ".pdf",
    ".py",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".png",
    ".jpg",
    ".jpeg",
    ".html",
    ".txt",
    ".json",
    ".jsonl",
}

# 嚴格簡體字元對照清單（常見技術情境簡體字）
SIMPLIFIED_CHAR_MAP = {
    "装": "裝",
    "浅": "淺",
    "随": "隨",
    "据": "據",
    "类": "類",
    "图": "圖",
    "阵": "陣",
    "详": "詳",
    "细": "細",
    "权": "權",
    "训": "訓",
    "练": "練",
    "编": "編",
    "译": "譯",
    "驱": "驅",
    "动": "動",
    "视": "視",
    "频": "頻",
    "线": "線",
    "块": "塊",
    "结": "結",
    "构": "構",
    "转": "轉",
    "换": "換",
    "链": "鏈",
    "学": "學",
    "习": "習",
    "简": "簡",
    "体": "體",
    "统": "統",
    "码": "碼",
    "络": "絡",
    "软": "軟",
    "显": "顯",
    "标": "標",
    "准": "準",
    "设": "設",
    "计": "計",
    "连": "連",
    "处": "處",
    "错": "錯",
    "误": "誤",
    "导": "導",
    "总": "總",
    "资": "資",
    "测": "測",
    "试": "試",
    "选": "選",
    "择": "擇",
    "关": "關",
    "键": "鍵",
    "词": "詞",
    "问": "問",
    "题": "題",
    "应": "應",
    "启": "啟",
    "监": "監",
    "数": "數",
    "网": "網",
    "优": "優",
    "执": "執",
}


def is_official_dump(rel_path_str: str) -> bool:
    """判斷該路徑是否屬於官方拆解手冊或第三方巨量參考資料庫。"""
    return any(marker in rel_path_str for marker in OFFICIAL_MARKERS)


def check_naming_issues(path: Path) -> list[str]:
    """詳細檢查檔案名稱是否存在格式或相容性問題。"""
    issues = []
    name = path.name

    # 1. 雙重 .md 副檔名檢查
    joined_suffixes = "".join(path.suffixes).lower()
    if joined_suffixes.count(".md") > 1:
        issues.append("雙重副檔名 (.md.md)")

    # 2. 非常見副檔名檢查
    if path.suffix.lower() not in KNOWN_EXTS:
        issues.append(f"異常副檔名 ({path.suffix})")

    # 3. 空白字元檢查
    if " " in name:
        issues.append("檔名包含空白字元")

    # 4. 特殊敏感字元檢查（冒號等在 Windows 或部分工具無法相容）
    if ":" in name:
        issues.append("檔名包含冒號 (:)")

    # 5. 簡體中文檢查（比對已知簡體字及 Big5/CP950 編碼測試）
    found_sc = []
    for char in name:
        if char in SIMPLIFIED_CHAR_MAP:
            found_sc.append(f"{char}→{SIMPLIFIED_CHAR_MAP[char]}")
        elif "\u4e00" <= char <= "\u9fff":
            try:
                char.encode("cp950")
            except UnicodeEncodeError:
                found_sc.append(f"{char}(GBK簡體)")

    if found_sc:
        unique_sc = list(dict.fromkeys(found_sc))
        issues.append(f"包含簡體字 ({', '.join(unique_sc)})")

    return issues


def scan_vault(root: Path, focus_mode: bool = True) -> tuple[list[dict], dict, list[dict]]:
    """遍歷指定筆記庫目錄並分析檔案屬性。"""
    entries = []
    dir_file_counts = {}
    issue_entries = []

    # 忽略產出的清單檔案自身
    generated_filenames = {
        "notes_manifest.jsonl",
        "notes_overview.md",
        "note_list.txt",
    }

    # 決定掃描根節點或特定子目錄
    is_scanning_whole_vault = (root == DEFAULT_ROOT)

    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.name in generated_filenames or p.name.startswith("."):
            continue

        rel = p.relative_to(DEFAULT_ROOT if is_scanning_whole_vault else root)
        top_dir = rel.parts[0] if len(rel.parts) > 1 else "_root"

        # 若在筆記庫根目錄執行且開啟聚焦模式，只納入指定 13 個核心資料夾
        if is_scanning_whole_vault and focus_mode:
            if top_dir not in FOCUS_DIRS:
                continue

        rel_str = rel.as_posix()
        parent_str = rel.parent.as_posix()

        official = is_official_dump(rel_str)
        issues = check_naming_issues(p)
        has_issue = len(issues) > 0

        entry = {
            "path": rel_str,
            "top_dir": top_dir,
            "parent": parent_str,
            "name": p.name,
            "suffix": p.suffix.lower(),
            "is_index": p.name == "_index.md",
            "is_official_dump": official,
            "naming_issue": has_issue,
            "issues": issues,
            "size_bytes": p.stat().st_size,
        }
        entries.append(entry)

        if has_issue:
            issue_entries.append(entry)

        dir_file_counts[parent_str] = dir_file_counts.get(parent_str, 0) + 1

    return entries, dir_file_counts, issue_entries


def generate_reports(root: Path, check_only: bool = False, focus_mode: bool = True) -> dict:
    """產出結構化 JSONL、Markdown 總覽及健檢統計。"""
    scope_desc = "13 大核心聚焦目錄" if (root == DEFAULT_ROOT and focus_mode) else str(root)
    print(f"[*] 開始掃描筆記庫（範圍：{scope_desc}）...")
    entries, dir_file_counts, issue_entries = scan_vault(root, focus_mode=focus_mode)

    total_files = len(entries)
    official_count = sum(1 for e in entries if e["is_official_dump"])
    core_count = total_files - official_count

    stats = {
        "total_files": total_files,
        "official_count": official_count,
        "core_count": core_count,
        "issue_count": len(issue_entries),
    }

    if check_only:
        print("\n=== 健檢模式（不覆寫任何檔案）===")
        print(f"範圍內總檔案數：{stats['total_files']} 篇")
        print(f"核心原創筆記數：{stats['core_count']} 篇")
        print(f"官方拆解檔數：{stats['official_count']} 篇")
        print(f"待處理命名問題檔案：{stats['issue_count']} 篇\n")

        if issue_entries:
            print("--- 命名問題清單 ---")
            for ie in issue_entries[:35]:
                print(f"  [!] {ie['path']} -> {'、'.join(ie['issues'])}")
            if len(issue_entries) > 35:
                print(f"  ... 以及其他 {len(issue_entries) - 35} 篇（請看 notes_overview.md 取得完整清單）")
        else:
            print("🎉 範圍內目前無命名健康問題！")
        return stats

    # 1. 產出結構化 notes_manifest.jsonl
    manifest_path = DEFAULT_ROOT / "notes_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for item in entries:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[+] 已產出結構化清單：{manifest_path.name} (共 {len(entries)} 筆記錄)")

    # 2. 產出精簡總覽 notes_overview.md
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    focus_list_str = "、".join(sorted(FOCUS_DIRS))
    overview_lines = [
        "# Obsidian 筆記庫精簡總覽與健康報告",
        "",
        f"> 產出時間：`{now_str}`  ",
        f"> 聚焦範圍（共 13 個核心資料夾）：`{focus_list_str}`",
        "",
        "## 一、 核心數據統計",
        "",
        f"- **納入檔案總數**：{total_files} 篇",
        f"- **個人原創與核心筆記**：{core_count} 篇",
        f"- **官方手冊拆解文件**：{official_count} 篇（已折疊於總覽區塊）",
        f"- **命名待優化檔案數**：{len(issue_entries)} 篇",
        "",
        "---",
        "",
        "## 二、 命名健康檢查警示清單",
        "",
    ]

    if issue_entries:
        overview_lines.append("| 檔案相對路徑 | 偵測問題 |")
        overview_lines.append("| :--- | :--- |")
        for ie in issue_entries:
            issues_str = "、".join(ie["issues"])
            overview_lines.append(f"| `{ie['path']}` | {issues_str} |")
    else:
        overview_lines.append("🎉 範圍內目前無任何命名健康問題！")

    overview_lines.extend([
        "",
        "---",
        "",
        "## 三、 各目錄結構與筆記清單（折疊官方拆解區）",
        "",
    ])

    printed_official_parents = set()
    current_parent = None

    for e in entries:
        parent = e["parent"]

        # 官方拆解區：折疊為單一資料夾筆數摘要
        if e["is_official_dump"]:
            if parent not in printed_official_parents:
                printed_official_parents.add(parent)
                cnt = dir_file_counts.get(parent, 0)
                overview_lines.append(f"- 📁 `{parent}/` *(官方拆解區，共 {cnt} 篇)*")
            continue

        # 核心筆記：依目錄分組輸出
        if parent != current_parent:
            current_parent = parent
            overview_lines.append(f"\n### 📂 `{parent}/`")

        flag = f" ⚠️ *[{', '.join(e['issues'])}]*" if e["naming_issue"] else ""
        if e["is_index"]:
            overview_lines.append(f"- 📌 `_index.md` (目錄導覽){flag}")
        else:
            overview_lines.append(f"- `{e['name']}`{flag}")

    overview_path = DEFAULT_ROOT / "notes_overview.md"
    with overview_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(overview_lines) + "\n")
    print(f"[+] 已產出知識庫總覽：{overview_path.name}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Obsidian 筆記庫自動化健檢與清單產出工具（預設聚焦 13 大核心工程目錄）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""範例：
  python3 vault_health_manifest.py               # 聚焦 13 大核心資料夾掃描並更新清單
  python3 vault_health_manifest.py --check-only  # 僅於終端機顯示健檢統計與問題檔案，不覆寫檔案
  python3 vault_health_manifest.py --all         # 掃描全知識庫（包含 Clippings、LLM_Wiki、research 等）
  python3 vault_health_manifest.py --path AI_system # 僅針對 AI_system 子目錄掃描
"""
    )
    parser.add_argument(
        "--path",
        type=str,
        default=str(DEFAULT_ROOT),
        help="指定要掃描的目錄路徑（預設為筆記庫根目錄）"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="純檢查模式：只輸出統計與異常檔名到終端機，不寫入檔案"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="掃描全知識庫所有目錄（關閉 13 大核心資料夾聚焦過濾）"
    )

    args = parser.parse_args()
    target_path = Path(args.path).resolve()

    if not target_path.exists() or not target_path.is_dir():
        print(f"[錯誤] 指定路徑不存在或非目錄：{target_path}", file=sys.stderr)
        sys.exit(1)

    focus_mode = not args.all
    stats = generate_reports(target_path, check_only=args.check_only, focus_mode=focus_mode)
    if not args.check_only:
        print("\n=== 掃描摘要 ===")
        print(f"總檔案數：{stats['total_files']}")
        print(f"核心筆記數：{stats['core_count']}")
        print(f"官方拆解檔數：{stats['official_count']}")
        print(f"命名待處理數：{stats['issue_count']}")


if __name__ == "__main__":
    main()
