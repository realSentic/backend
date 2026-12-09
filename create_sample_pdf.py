"""
Creates a genuine multi-page educational PDF (`sample_study_guide.pdf`) using
only the Python standard library (`zlib`) so you can immediately test the full
PDF validation -> extraction -> Q&A generation -> SQLite -> JSON -> Godot 4.6
pipeline without hunting for an external PDF file.
"""

from __future__ import annotations

from pathlib import Path
import zlib


def _build_pdf_page_stream(lines: list[str]) -> bytes:
    commands = ["BT", "/F1 12 Tf", "50 750 Td", "18 TL"]
    for idx, line in enumerate(lines):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx == 0:
            commands.append(f"({escaped}) Tj")
        else:
            commands.append(f"T* ({escaped}) Tj")
    commands.append("ET")
    raw = "\n".join(commands).encode("latin-1")
    return zlib.compress(raw)


def generate_sample_pdf(output_path: str | Path = "sample_study_guide.pdf") -> Path:
    pages_lines = [
        [
            "KnowBound Sample Study Guide - Chapter 1: Operating Systems",
            "An Operating System is system software that manages computer hardware and",
            "software resources while providing common services for computer programs.",
            "The Kernel is the core component of an operating system that directly",
            "controls memory allocation, CPU scheduling, and device input/output.",
            "Primary operating system functions include process management, memory",
            "management, file system organization, and device driver coordination.",
        ],
        [
            "Chapter 2: Process Scheduling and Virtual Memory",
            "Context Switching is the procedure of saving the state of a running process",
            "and restoring the saved state of another process on the CPU.",
            "Virtual Memory is a memory management capability that maps virtual addresses",
            "used by a program into physical addresses in main computer memory.",
            "Common CPU scheduling algorithms include First-Come First-Served, Shortest",
            "Job Next, Priority Scheduling, and Round Robin time slicing.",
        ],
    ]

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font, then (Page + Stream) pairs
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{4 + i * 2} 0 R" for i in range(len(pages_lines)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages_lines)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for i, lines in enumerate(pages_lines):
        page_obj_num = 4 + i * 2
        stream_obj_num = page_obj_num + 1
        compressed = _build_pdf_page_stream(lines)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {stream_obj_num} 0 R >>".encode("ascii")
        )
        objects.append(
            f"<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + compressed
            + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(out))
    return target


if __name__ == "__main__":
    dest = generate_sample_pdf(Path(__file__).resolve().parent / "sample_study_guide.pdf")
    print(f"Created sample PDF at: {dest}")
