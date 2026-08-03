from __future__ import annotations

import hashlib
import math
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import nbformat
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SOURCE_HASH = "FE1824F441E303D0F16C774B7B2C099933961229D372E325EC7D08105EA1F9BD"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def count_ppt_slides(path: Path) -> tuple[int, int]:
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("ppt/presentation.xml"))
        slides = root.findall(".//{http://schemas.openxmlformats.org/presentationml/2006/main}sldId")
        note_files = [name for name in archive.namelist() if name.startswith("ppt/notesSlides/notesSlide") and name.endswith(".xml")]
        sourced_notes = sum(b"[Sources]" in archive.read(name) for name in note_files)
    return len(slides), sourced_notes


def main() -> None:
    source = ROOT / "分布式学习安全基础与前沿调研（赵成成）.docx"
    assert sha256(source) == EXPECTED_SOURCE_HASH, "原始任务 Word 哈希发生变化"

    expected = [
        ROOT / "deliverables" / "分布式学习安全基础与前沿调研_技术报告.docx",
        ROOT / "deliverables" / "分布式学习安全基础与前沿调研_技术报告.pdf",
        ROOT / "deliverables" / "分布式学习安全基础与前沿调研_答辩演示.pptx",
        ROOT / "notebooks" / "01_reproducible_experiments.ipynb",
        ROOT / "artifacts" / "results" / "summary.csv",
        ROOT / "artifacts" / "results" / "real_data_summary.csv",
        ROOT / "artifacts" / "results" / "heterogeneity_ablation.csv",
        ROOT / "artifacts" / "results" / "byzantine_ablation.csv",
    ]
    for path in expected:
        assert path.is_file() and path.stat().st_size > 100, f"缺失或为空：{path}"

    with zipfile.ZipFile(expected[0]) as archive:
        assert archive.testzip() is None
        media = [name for name in archive.namelist() if name.startswith("word/media/")]
        assert len(media) == 5, f"报告插图数量异常：{len(media)}"

    slides, sourced_notes = count_ppt_slides(expected[2])
    assert slides == 10
    assert sourced_notes == 10, f"只有 {sourced_notes}/10 页含来源备注"

    notebook = nbformat.read(expected[3], as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    errors = [output for cell in code_cells for output in cell.get("outputs", []) if output.get("output_type") == "error"]
    assert len(code_cells) == 8 and not errors
    assert all(cell.get("execution_count") is not None for cell in code_cells)

    summary = pd.read_csv(expected[4]).set_index("algorithm")
    assert summary.seeds.eq(5).all()
    assert summary.loc["D-PSGD + Byzantine", "test_loss_mean"] > 1e20
    assert summary.loc["Robust D-PSGD + Byzantine", "test_accuracy_mean"] > 0.60
    real = pd.read_csv(expected[5])
    assert real.seeds.eq(5).all() and real.test_accuracy_mean.min() > 0.95
    attacks = pd.read_csv(expected[7])
    attack_25 = attacks[attacks.n_byzantine == 2].groupby("algorithm").test_accuracy.mean()
    assert attack_25["Coordinate median"] - attack_25["Mean aggregation"] > 0.10

    print("Release audit passed")
    print(f"source_sha256={EXPECTED_SOURCE_HASH}")
    print(f"deliverables=3, ppt_slides={slides}, sourced_notes={sourced_notes}")
    print(f"notebook_code_cells={len(code_cells)}, notebook_errors={len(errors)}")
    print("results=main+heterogeneity+byzantine+real-data")


if __name__ == "__main__":
    main()
