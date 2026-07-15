#!/usr/bin/env python3
"""Regenerate gear tables from ../fastcdc-rs/src/v2020/mod.rs into Rust + C headers."""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "fastcdc-rs" / "src" / "v2020" / "mod.rs"


def extract_arr(src: str, name: str) -> list[str]:
    m = re.search(rf"const {name}: \[u64; \d+\] = \[([\s\S]*?)\];", src)
    if not m:
        raise SystemExit(f"missing {name}")
    return re.findall(r"0x[0-9a-fA-F]+|\b0\b", m.group(1))


def fmt(vals: list[str], per: int = 4) -> str:
    lines = []
    for i in range(0, len(vals), per):
        lines.append("    " + ", ".join(vals[i : i + per]) + ",")
    return "\n".join(lines)


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    masks, gear, gear_ls = extract_arr(text, "MASKS"), extract_arr(text, "GEAR"), extract_arr(
        text, "GEAR_LS"
    )
    assert len(masks) == 26 and len(gear) == 256 and len(gear_ls) == 256

    c_path = ROOT / "cuda" / "include" / "gear_tables.h"
    c_path.parent.mkdir(parents=True, exist_ok=True)
    c_path.write_text(
        f"""#pragma once
#include <stdint.h>

/* Auto-generated from fastcdc-rs v2020 — do not edit by hand. */

static const uint64_t FASTCDC_MASKS[26] = {{
{fmt(masks)}
}};

static const uint64_t FASTCDC_GEAR[256] = {{
{fmt(gear)}
}};

static const uint64_t FASTCDC_GEAR_LS[256] = {{
{fmt(gear_ls)}
}};
""",
        encoding="utf-8",
    )

    rs_path = ROOT / "src" / "tables.rs"
    rs_path.write_text(
        f"""//! Gear hash tables and masks ported from fastcdc-rs v2020.

#[rustfmt::skip]
pub const MASKS: [u64; 26] = [
{fmt(masks)}
];

#[rustfmt::skip]
pub const GEAR: [u64; 256] = [
{fmt(gear)}
];

#[rustfmt::skip]
pub const GEAR_LS: [u64; 256] = [
{fmt(gear_ls)}
];
""",
        encoding="utf-8",
    )
    print(f"wrote {c_path}")
    print(f"wrote {rs_path}")


if __name__ == "__main__":
    main()
