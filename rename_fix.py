#!/usr/bin/env python3
"""
Obsidian 筆記庫命名修正腳本
功能：
  1. md 筆記檔名中的空白字元 → 底線（跳過圖片與官方拆解文件）
  2. 簡體字「浅」→ 繁體「淺」（針對 dma-buf 系列）
  3. 乾跑模式：--dry-run 只預覽，不實際改名
  4. 實際執行：同步更新筆記內部的 [[wikilink]] 引用

用法：
  python3 rename_fix.py --dry-run   # 預覽所有會被改名的檔案
  python3 rename_fix.py             # 實際執行
"""

import argparse
import os
import re
from pathlib import Path

# ── 設定 ──────────────────────────────────────────────────────────────────────
ROOT = Path("/home/eray/NOTE/OBSIDIAN_NOTES")

# 只處理這些目錄（排除 LLM_Wiki、Clippings、project、research）
FOCUS_DIRS = {
    "AI_system", "computer_vision", "edge_AI", "embedded",
    "experiments", "failed_idea", "foundation", "infrastructure",
    "math", "processor_architecture", "streaming_media", "systems_intelligence",
}

# 完全跳過的目錄
SKIP_DIRS = {".git", ".obsidian", ".trash", "__pycache__", ".venv",
             "venv", ".gemini", ".claude", "LLM_Wiki", "Clippings",
             "project", "research"}

# 官方拆解文件標記：跳過這些子目錄內的圖片重命名（md 仍處理）
OFFICIAL_MARKERS = {
    "CMake30天", "DeepStream", "TensorRT", "CUDA", "Jetson",
    "Video_Codec_SDK", "GStreamer_official",
}

# 圖片副檔名：跳過（改名後 Obsidian wikilink 會斷）
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"}

# 簡體字修正對照表（只修正確定有問題的）
SIMPLIFIED_FIX = {
    "浅": "淺",
}

# ── 工具函式 ──────────────────────────────────────────────────────────────────

def should_skip_dir(d: Path) -> bool:
    """判斷此目錄是否跳過"""
    for part in d.parts:
        if part in SKIP_DIRS:
            return True
    return False


def in_focus_dir(p: Path) -> bool:
    """判斷檔案是否在 FOCUS_DIRS 下"""
    rel = p.relative_to(ROOT)
    if rel.parts:
        return rel.parts[0] in FOCUS_DIRS
    return False


def fix_stem(stem: str) -> str:
    """
    修正檔名主體（不含副檔名）：
    1. 簡體字替換
    2. 命名空間冒號 :: → 雙底線 __（std::vector → std__vector）
    3. 殘餘單冒號 : → 底線
    4. 空白字元 → 底線
    """
    # 1. 簡體字
    for simp, trad in SIMPLIFIED_FIX.items():
        stem = stem.replace(simp, trad)
    # 2. 命名空間冒號（先處理雙冒號，避免被單冒號規則截斷）
    stem = stem.replace("::", "__")
    # 3. 殘餘單冒號
    stem = stem.replace(":", "_")
    # 4. 空白 → 底線
    stem = stem.replace(" ", "_")
    return stem


def collect_renames(dry_run: bool) -> list[tuple[Path, Path]]:
    """
    掃描全庫，收集需要改名的 (old_path, new_path) 清單。
    只處理 .md 檔，跳過圖片。
    """
    renames = []

    for top in sorted(ROOT.iterdir()):
        if top.name not in FOCUS_DIRS:
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            d = Path(dirpath)
            # 過濾跳過目錄
            dirnames[:] = [
                x for x in dirnames
                if x not in SKIP_DIRS
            ]
            for fname in filenames:
                fpath = d / fname
                suffix = fpath.suffix.lower()

                # 只處理 .md
                if suffix != ".md":
                    continue

                stem = fpath.stem
                new_stem = fix_stem(stem)

                if new_stem == stem:
                    continue  # 不需要改名

                new_path = fpath.with_name(new_stem + fpath.suffix)
                renames.append((fpath, new_path))

    return renames


def update_wikilinks(md_file: Path, rename_map: dict[str, str]):
    """
    更新 md_file 內部的 [[old_stem]] → [[new_stem]] wikilink。
    rename_map: { old_stem: new_stem }
    """
    try:
        content = md_file.read_text(encoding="utf-8")
    except Exception:
        return

    changed = False
    for old_stem, new_stem in rename_map.items():
        # 匹配 [[old_stem]] 或 [[old_stem|顯示文字]] 或 [[path/old_stem]]
        pattern = re.compile(
            r'\[\[([^\]]*?)' + re.escape(old_stem) + r'([^\]]*?)\]\]'
        )
        def replacer(m, o=old_stem, n=new_stem):
            inner = m.group(0)[2:-2]
            new_inner = inner.replace(o, n, 1)
            return f"[[{new_inner}]]"

        new_content = pattern.sub(replacer, content)
        if new_content != content:
            content = new_content
            changed = True

    if changed:
        md_file.write_text(content, encoding="utf-8", newline="\n")


# ── 主程式 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Obsidian 筆記庫命名修正工具")
    parser.add_argument("--dry-run", action="store_true",
                        help="只預覽，不實際改名")
    args = parser.parse_args()

    print(f"[*] 掃描範圍：{ROOT}")
    print(f"[*] 模式：{'乾跑預覽（不改名）' if args.dry_run else '實際執行'}")
    print()

    renames = collect_renames(args.dry_run)

    if not renames:
        print("[+] 沒有需要修正的檔名，全部符合規範！")
        return

    # 顯示預覽
    print(f"[!] 共找到 {len(renames)} 個需要改名的 .md 檔：\n")
    for old, new in renames:
        rel_old = old.relative_to(ROOT)
        rel_new = new.relative_to(ROOT)
        print(f"  {rel_old}")
        print(f"    → {rel_new.name}")
        print()

    if args.dry_run:
        print("[*] 乾跑模式，未實際改名。確認無誤後執行：python3 rename_fix.py")
        return

    # 確認
    confirm = input(f"確定要改名 {len(renames)} 個檔案嗎？[y/N] ").strip().lower()
    if confirm != "y":
        print("取消。")
        return

    # 建立 rename_map 供 wikilink 更新用
    rename_map = {old.stem: new.stem for old, new in renames}

    # 先收集全庫所有 md（需更新 wikilink）
    all_mds = []
    for top in sorted(ROOT.iterdir()):
        if top.name in SKIP_DIRS:
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = [x for x in dirnames if x not in SKIP_DIRS]
            for fname in filenames:
                if fname.endswith(".md"):
                    all_mds.append(Path(dirpath) / fname)

    # 步驟一：更新全庫 wikilink（改名前先更新，避免找不到舊檔名）
    print(f"\n[1/2] 更新全庫 wikilink（共 {len(all_mds)} 個 md 檔）...")
    for md in all_mds:
        update_wikilinks(md, rename_map)
    print("    完成")

    # 步驟二：實際改名
    print(f"\n[2/2] 執行改名...")
    success = 0
    fail = 0
    for old, new in renames:
        try:
            if new.exists():
                print(f"  [跳過] 目標已存在：{new.name}")
                fail += 1
                continue
            old.rename(new)
            print(f"  [OK] {old.name} → {new.name}")
            success += 1
        except Exception as e:
            print(f"  [ERR] {old.name}：{e}")
            fail += 1

    print(f"\n[+] 完成：成功 {success} 個，跳過/失敗 {fail} 個")
    print("[*] 建議重新執行 vault_health_manifest.py --all 確認結果")


if __name__ == "__main__":
    main()
