#!/usr/bin/env python3
"""
pg_cpjit — Build-Time Copy-and-Patch Stencil Extractor (macOS ARM64 Mach-O & Linux ELF x86-64/ARM64).

Parses `build/stencils.o` compiled by `clang -O3 -c` and generates `build/stencils_gen.h` containing:
  - Raw machine-code bytes for every `st_*` stencil (with trailing `b __cp_next` stripped so
    sequential stencils fall straight through with ZERO branch overhead!)
  - Exact relocation/patch descriptors for:
      * 64-bit magic sentinel holes HOLE_0..HOLE_7 (4-insn MOVZ/MOVK on ARM64; 8B imm64 on x86-64)
      * Intra-expression jump targets __cp_next, __cp_jump0, __cp_jump1 (BRANCH26 / COND19 / REL32)
"""
import os
import platform
import re
import subprocess
import sys

# Distinct 64-bit magic sentinel constants (no 16-bit chunk shared across any two holes!)
HOLE_MAGICS = [
    0x5A116B117C118D11,
    0x5A226B227C228D22,
    0x5A336B337C338D33,
    0x5A446B447C448D44,
    0x5A556B557C558D55,
    0x5A666B667C668D66,
    0x5A776B777C778D77,
    0x5A886B887C888D88,
]

JUMP_SYMS = {
    "__cp_next": 0,
    "___cp_next": 0,
    "__cp_jump0": 1,
    "___cp_jump0": 1,
    "__cp_jump1": 2,
    "___cp_jump1": 2,
}


def decode_arm64_mov_imm16(word):
    """If ARM64 word is 32-bit or 64-bit MOVZ/MOVK, return (is_movk, rd, hw, imm16) else None."""
    top9 = (word >> 23) & 0x1FF
    if top9 in (0x1A5, 0x0A5):
        is_movk = False
    elif top9 in (0x1E5, 0x0E5):
        is_movk = True
    else:
        return None
    hw = (word >> 21) & 3
    imm16 = (word >> 5) & 0xFFFF
    rd = word & 0x1F
    return (is_movk, rd, hw, imm16)


def extract_darwin_arm64(obj_path):
    """Extract stencils from macOS ARM64 Mach-O object using `otool -tV` and `otool -rv`."""
    env = os.environ.copy()
    if os.path.exists("/Applications/Xcode.app/Contents/Developer"):
        env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"

    # 1. Raw hex words + symbol labels via `otool -t` and `nm -n`
    nm_out = subprocess.check_output(["nm", "-n", obj_path], text=True, env=env)
    syms = []
    for line in nm_out.splitlines():
        m = re.match(r"^([0-9a-fA-F]+)\s+[Tt]\s+(_st_\w+)$", line.strip())
        if m:
            syms.append((int(m.group(1), 16), m.group(2).lstrip("_")))

    # Read full __TEXT,__text bytes via `otool -t`
    ot_t = subprocess.check_output(["otool", "-t", obj_path], text=True, env=env)
    text_words = {}
    max_addr = 0
    for line in ot_t.splitlines():
        m = re.match(r"^([0-9a-fA-F]+)\s+(.+)$", line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        for tok in m.group(2).strip().split():
            if len(tok) == 8 and all(c in "0123456789abcdefABCDEF" for c in tok):
                text_words[addr] = int(tok, 16)
                addr += 4
                if addr > max_addr:
                    max_addr = addr

    # Parse relocations via `otool -rv`
    ot_r = subprocess.check_output(["otool", "-rv", obj_path], text=True, env=env)
    relocs = {}  # addr -> (rtype, sym)
    in_text_reloc = False
    for line in ot_r.splitlines():
        if line.startswith("Relocation information (__TEXT,__text)"):
            in_text_reloc = True
            continue
        if line.startswith("Relocation information ("):
            in_text_reloc = False
            continue
        if not in_text_reloc:
            continue
        parts = line.split()
        if len(parts) >= 7 and re.match(r"^[0-9a-fA-F]+$", parts[0]):
            raddr = int(parts[0], 16)
            rtype = parts[4]
            rsym = parts[6]
            relocs[raddr] = (rtype, rsym)

    # Sort symbols and slice each stencil
    syms.sort(key=lambda x: x[0])
    stencils = []
    for idx, (start_addr, name) in enumerate(syms):
        end_addr = syms[idx + 1][0] if idx + 1 < len(syms) else max_addr
        words = []
        for a in range(start_addr, end_addr, 4):
            if a in text_words:
                words.append((a, text_words[a]))

        # Trim trailing NOP padding (0xD503201F) emitted for alignment between functions
        while words and words[-1][1] == 0xD503201F and words[-1][0] not in relocs:
            words.pop()

        # Strip trailing unconditional `b __cp_next` so stencils concatenate linearly!
        fallthrough = False
        if words:
            last_addr, last_w = words[-1]
            if last_addr in relocs:
                rtype, rsym = relocs[last_addr]
                if rsym in JUMP_SYMS and JUMP_SYMS[rsym] == 0 and (last_w >> 26) == 0x05:
                    words.pop()
                    fallthrough = True

        # Find all 64-bit sentinel hole patches (4 MOVZ/MOVK instructions per hole)
        patches = []
        # Map each 16-bit sentinel chunk -> (hole_id, hw)
        chunk_map = {}
        for hid, magic in enumerate(HOLE_MAGICS):
            for hw in range(4):
                chunk_map[(hw, (magic >> (hw * 16)) & 0xFFFF)] = hid

        for off_idx, (a, w) in enumerate(words):
            byte_off = a - start_addr
            if a in relocs:
                rtype, rsym = relocs[a]
                if rsym in JUMP_SYMS:
                    jid = JUMP_SYMS[rsym]
                    if "BR26" in rtype or "BRANCH26" in rtype:
                        patches.append(("PATCH_ARM64_B26", byte_off, jid, 0))
                    else:
                        raise RuntimeError(f"Unsupported jump reloc {rtype} in {name} at +{byte_off}")
                else:
                    raise RuntimeError(
                        f"Unexpected external relocation {rtype} -> {rsym} in {name} at +{byte_off}! "
                        f"All external calls must use HOLE_PTR(k)!"
                    )
                continue

            dec = decode_arm64_mov_imm16(w)
            if dec is not None:
                is_movk, rd, hw, imm16 = dec
                if (hw, imm16) in chunk_map:
                    hid = chunk_map[(hw, imm16)]
                    patches.append(("PATCH_ARM64_MOV16", byte_off, hid, hw))

        raw_bytes = bytearray()
        for _, w in words:
            raw_bytes.extend(w.to_bytes(4, "little"))

        # Integrity assertion: every referenced hole_id must have balanced hw=0,1,2,3 chunks
        hw_counts = {}
        for kind, _, hid, hw in patches:
            if kind == "PATCH_ARM64_MOV16":
                hw_counts.setdefault(hid, [0, 0, 0, 0])[hw] += 1
        for hid, cnts in hw_counts.items():
            if len(set(cnts)) != 1 or cnts[0] == 0:
                raise RuntimeError(
                    f"CORRUPT HOLE {hid} in stencil {name}: hw counts={cnts} "
                    f"(compiler folded an offset or truncated the 64-bit sentinel!)"
                )

        stencils.append((name, bytes(raw_bytes), patches, fallthrough))
    return stencils, "ARM64"


def extract_linux_elf(obj_path):
    """Extract stencils from Linux ELF (x86-64 or ARM64) using `objdump -dr` and `nm -n`."""
    arch = "ARM64" if platform.machine() in ("aarch64", "arm64") else "X86_64"
    nm_out = subprocess.check_output(["nm", "-n", obj_path], text=True)
    syms = []
    for line in nm_out.splitlines():
        m = re.match(r"^([0-9a-fA-F]+)\s+[Tt]\s+(st_\w+)$", line.strip())
        if m:
            syms.append((int(m.group(1), 16), m.group(2)))
    syms.sort(key=lambda x: x[0])

    # Extract raw .text section bytes. objcopy -O binary dumps the section
    # contents verbatim (no text parsing). The previous objdump -s text parser
    # silently dropped the final partial hex group of the LAST objdump -s line,
    # truncating the last stencil's bytes (-> cut-off trailing jmp instruction,
    # whose rel32 patch then clobbered the next stencil at runtime -> SIGSEGV).
    od_s = subprocess.check_output(
        ["objcopy", "-O", "binary", "--only-section=.text", obj_path, "/dev/stdout"],
        stderr=subprocess.DEVNULL,
    )
    text_bytes = bytearray(od_s)

    od_r = subprocess.check_output(["objdump", "-r", obj_path], text=True)
    relocs = {}
    in_text = False
    for line in od_r.splitlines():
        if "RELOCATION RECORDS FOR [.text]" in line:
            in_text = True
            continue
        if line.startswith("RELOCATION RECORDS FOR"):
            in_text = False
            continue
        if not in_text:
            continue
        parts = line.split()
        if len(parts) >= 3 and re.match(r"^[0-9a-fA-F]+$", parts[0]):
            raddr = int(parts[0], 16)
            rtype = parts[1]
            rsym = parts[2].split("-")[0].split("+")[0]
            relocs[raddr] = (rtype, rsym)

    stencils = []
    for idx, (start_addr, name) in enumerate(syms):
        end_addr = syms[idx + 1][0] if idx + 1 < len(syms) else len(text_bytes)
        code = bytearray(text_bytes[start_addr:end_addr])
        patches = []
        fallthrough = False

        if arch == "X86_64":
            # Trim trailing 0x90/0x66 alignment NOPs
            while code and code[-1] == 0x90 and (start_addr + len(code) - 1) not in relocs:
                code.pop()
            # Strip trailing 5-byte `jmp __cp_next` (E9 xx xx xx xx)
            if len(code) >= 5 and code[-5] == 0xE9:
                ra = start_addr + len(code) - 4
                if ra in relocs and relocs[ra][1] in JUMP_SYMS and JUMP_SYMS[relocs[ra][1]] == 0:
                    code = code[:-5]
                    fallthrough = True
            # Find 8-byte magic holes
            for hid, magic in enumerate(HOLE_MAGICS):
                needle = magic.to_bytes(8, "little")
                pos = 0
                while True:
                    hit = code.find(needle, pos)
                    if hit < 0:
                        break
                    patches.append(("PATCH_X86_IMM64", hit, hid, 0))
                    pos = hit + 8
            # Find jump relocations
            for ra, (rtype, rsym) in relocs.items():
                if start_addr <= ra < start_addr + len(code):
                    if rsym in JUMP_SYMS:
                        # Direct-branch relocs only: E9 (jmp) / E8 (call) with PLT32/PC32.
                        # R_X86_64_GOTPCRELX etc. means `jmp *GOT(%rip)` (indirect via a
                        # GOT slot) — the rel32 patch would then be interpreted as an
                        # ABSOLUTE address -> non-canonical jump -> SIGSEGV at runtime.
                        if rtype not in ("R_X86_64_PLT32", "R_X86_64_PC32"):
                            raise RuntimeError(
                                f"Unsupported branch reloc {rtype} -> {rsym} in {name} at {ra:#x}. "
                                f"Compile stencils WITHOUT -fno-plt so branch holes use direct "
                                f"`jmp/call rel32` (E9/E8 + R_X86_64_PLT32)."
                            )
                        patches.append(("PATCH_X86_REL32", ra - start_addr, JUMP_SYMS[rsym], 0))
                    else:
                        raise RuntimeError(f"Unexpected reloc {rtype} -> {rsym} in {name}")
        else:
            # Linux ARM64 ELF: same 4-byte word scan as Darwin ARM64
            while len(code) >= 4 and int.from_bytes(code[-4:], "little") == 0xD503201F:
                code = code[:-4]
            if len(code) >= 4:
                la = start_addr + len(code) - 4
                lw = int.from_bytes(code[-4:], "little")
                if la in relocs and relocs[la][1] in JUMP_SYMS and JUMP_SYMS[relocs[la][1]] == 0 and (lw >> 26) == 0x05:
                    code = code[:-4]
                    fallthrough = True
            chunk_map = {(hw, (m >> (hw * 16)) & 0xFFFF): hid for hid, m in enumerate(HOLE_MAGICS) for hw in range(4)}
            for off in range(0, len(code), 4):
                a = start_addr + off
                w = int.from_bytes(code[off:off+4], "little")
                if a in relocs:
                    rtype, rsym = relocs[a]
                    if rsym in JUMP_SYMS:
                        patches.append(("PATCH_ARM64_B26", off, JUMP_SYMS[rsym], 0))
                    else:
                        raise RuntimeError(f"Unexpected reloc {rtype} -> {rsym} in {name}")
                    continue
                dec = decode_arm64_mov_imm16(w)
                if dec and (dec[2], dec[3]) in chunk_map:
                    patches.append(("PATCH_ARM64_MOV16", off, chunk_map[(dec[2], dec[3])], dec[2]))

        stencils.append((name, bytes(code), patches, fallthrough))
    return stencils, arch


def emit_header(stencils, arch, out_path):
    lines = [
        "/* AUTO-GENERATED by tools/extract_stencils.py — DO NOT EDIT */",
        "#ifndef PG_CPJIT_STENCILS_GEN_H",
        "#define PG_CPJIT_STENCILS_GEN_H",
        "#include <stdint.h>",
        "#include <stddef.h>",
        f"#define CPJIT_ARCH_{arch} 1",
        "",
        "typedef enum CpPatchKind {",
        "    PATCH_ARM64_MOV16 = 0,",
        "    PATCH_ARM64_B26   = 1,",
        "    PATCH_X86_IMM64   = 2,",
        "    PATCH_X86_REL32   = 3",
        "} CpPatchKind;",
        "",
        "typedef struct CpPatch {",
        "    uint16_t offset;",
        "    uint8_t  kind;",
        "    uint8_t  hole_id; /* 0..7 for U64 holes; 0=next, 1=jump0, 2=jump1 for branches */",
        "    uint8_t  hw;      /* ARM64 16-bit chunk index 0..3 */",
        "} CpPatch;",
        "",
        "typedef struct CpStencil {",
        "    const char    *name;",
        "    const uint8_t *code;",
        "    uint16_t       code_len;",
        "    const CpPatch *patches;",
        "    uint16_t       num_patches;",
        "    uint8_t        fallthrough;",
        "} CpStencil;",
        "",
        "typedef enum CpStencilId {",
    ]
    for name, _, _, _ in stencils:
        lines.append(f"    ST_{name[3:].upper()},")
    lines.append("    ST_COUNT")
    lines.append("} CpStencilId;")
    lines.append("")

    for name, code, patches, _ in stencils:
        hex_bytes = ", ".join(f"0x{b:02x}" for b in code) if code else "0x00"
        lines.append(f"static const uint8_t cp_code_{name}[] = {{ {hex_bytes} }};")
        if patches:
            p_entries = ", ".join(
                f"{{ {off}, {kind}, {hid}, {hw} }}" for kind, off, hid, hw in patches
            )
            lines.append(f"static const CpPatch cp_patch_{name}[] = {{ {p_entries} }};")
        else:
            lines.append(f"static const CpPatch cp_patch_{name}[1] = {{ {{ 0, 0, 0, 0 }} }};")

    lines.append("")
    lines.append("static const CpStencil cp_stencils[ST_COUNT] = {")
    for name, code, patches, ft in stencils:
        lines.append(
            f'    [ST_{name[3:].upper()}] = {{ "{name}", cp_code_{name}, {len(code)}, '
            f"cp_patch_{name}, {len(patches)}, {1 if ft else 0} }},"
        )
    lines.append("};")
    lines.append("")
    lines.append("#endif /* PG_CPJIT_STENCILS_GEN_H */")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(f"Usage: {sys.argv[0]} <build/stencils.o> <build/stencils_gen.h>")
    obj_path, out_path = sys.argv[1], sys.argv[2]
    if platform.system() == "Darwin":
        stencils, arch = extract_darwin_arm64(obj_path)
    else:
        stencils, arch = extract_linux_elf(obj_path)
    emit_header(stencils, arch, out_path)
    total_b = sum(len(c) for _, c, _, _ in stencils)
    total_p = sum(len(p) for _, _, p, _ in stencils)
    print(f"[extract_stencils] Extracted {len(stencils)} {arch} stencils ({total_b} B code, {total_p} patches) -> {out_path}")
