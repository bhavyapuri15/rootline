"""Pinned sources for the real-world datasets D1-D4.

Every file is fetched from a fixed URL (a commit, a dataset revision or a versioned record) and
must match the SHA-256 recorded here. Raw files live under var/datasets/raw/ (git-ignored) and
are never committed. docs/DATASETS.md is the human-readable version of this table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rootline.config import VAR_DIR

RAW_DIR = VAR_DIR / "datasets" / "raw"


@dataclass(frozen=True)
class RawFile:
    name: str                 # local file name inside RAW_DIR/<dataset>/
    url: str
    sha256: str
    size: int


@dataclass(frozen=True)
class Source:
    dataset: str              # D1..D4
    key: str                  # short name, also the split directory name
    title: str
    homepage: str
    version: str              # what the URLs are pinned to
    licence: str
    citation: str
    files: tuple[RawFile, ...] = field(default_factory=tuple)

    @property
    def raw_dir(self) -> Path:
        return RAW_DIR / self.key


_MAINTIE_COMMIT = "825e7710e4129598da997276a38b3cb40b200bc2"
_FSIQ_REVISION = "5f9a736201916597345285bb6e712e3b8f4f0cfe"

MAINTNET = Source(
    dataset="D1", key="maintnet",
    title="MaintNet aviation maintenance logbook (deidentified) with problem-type annotation",
    homepage="https://people.rit.edu/fa3019/MaintNet/data_aviation.html",
    version="MaintNet site file as of 2026-12-03 (no versioning upstream; pinned by SHA-256); "
            "annotation: Zenodo record 17815628 published 2025-12-04 (DOI 10.5281/zenodo.17815628)",
    licence="MaintNet: no explicit licence published; the site asks users to acknowledge MaintNet and the "
            "resource owner (University of North Dakota aviation program) - research use, not redistributed here. "
            "Annotation: CC-BY-4.0.",
    citation="Akhbardeh, F., Desell, T., Zampieri, M. (2020). MaintNet: A Collaborative Open-Source Library for "
             "Predictive Maintenance Language Resources. COLING 2020: System Demonstrations, pp. 7-11. "
             "Akhbardeh, F., Desell, T., Zampieri, M. (2020). NLP Tools for Predictive Maintenance Records in "
             "MaintNet. AACL-IJCNLP 2020: System Demonstrations, pp. 26-32. "
             "Naghdipour, A. (2025). Annotated Maintenance Logbook [Data set]. Zenodo. "
             "https://doi.org/10.5281/zenodo.17815628",
    files=(
        RawFile("maintnet_aviation_dataset_deidentified.csv",
                "https://people.rit.edu/fa3019/technical/data/maintnet_aviation_dataset_deidentified.csv",
                "a70daa27ba9c44a68617d69be1352be7fde003145ca142cbe0b7b51e197c6c3a", 504992),
        RawFile("annotated_maintenance_logbook.csv",
                "https://zenodo.org/records/17815628/files/Annotated%20Maintenance%20logbook.csv?download=1",
                "36f0611aa5a244b6be3000da460d4b4e48327a8692a50c1dd40126d659c5ab81", 931358),
    ),
)

MAINTIE = Source(
    dataset="D2", key="maintie",
    title="MaintIE gold and silver maintenance work-order corpora",
    homepage="https://github.com/nlp-tlp/maintie",
    version=f"git commit {_MAINTIE_COMMIT}",
    licence="MIT",
    citation="Bikaun, T. K., French, T., Stewart, M., Liu, W., Hodkiewicz, M. (2024). MaintIE: A Fine-Grained "
             "Annotation Schema and Benchmark for Information Extraction from Maintenance Short Texts. "
             "LREC-COLING 2024, pp. 10939-10951. https://aclanthology.org/2024.lrec-main.954",
    files=tuple(
        RawFile(name, f"https://raw.githubusercontent.com/nlp-tlp/maintie/{_MAINTIE_COMMIT}/data/{name}", sha, size)
        for name, sha, size in (
            ("gold_release.json", "ef811cf4ffd0c90e6a13b1369e24e9d1d08f9a294d873ab4fb1a580096d7d6e0", 817880),
            ("silver_release.json", "af8f785e5c03fdaefeb9b94dad7d24cbd030c2fa4b53ee452069d035f4bf4877", 4607249),
            ("scheme.json", "0352bd240953829105d3017caf72dbf008e9c2ceee201add1ade22d818b582c0", 134144),
        )
    ),
)

HDFS = Source(
    dataset="D3", key="hdfs_v1",
    title="Loghub HDFS_v1 (labelled block sessions)",
    homepage="https://github.com/logpai/loghub",
    version="Zenodo record 8196385 (DOI 10.5281/zenodo.8196385), file HDFS_v1.zip",
    licence="Loghub licence: freely available for research or academic work only; any use or distribution must "
            "refer to https://github.com/logpai/loghub and cite the Loghub paper.",
    citation="Xu, W., Huang, L., Fox, A., Patterson, D., Jordan, M. (2009). Detecting Large-Scale System Problems "
             "by Mining Console Logs. SOSP 2009. "
             "Zhu, J., He, S., He, P., Liu, J., Lyu, M. R. (2023). Loghub: A Large Collection of System Log "
             "Datasets for AI-driven Log Analytics. ISSRE 2023.",
    files=(
        RawFile("HDFS_v1.zip", "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1",
                "04f919f2185821f23f045dca611a7586429bdabc601bd7b43f30005f8e289b01", 186645559),
    ),
)

FAILURESENSORIQ = Source(
    dataset="D4", key="failuresensoriq",
    title="FailureSensorIQ single-correct multiple-choice QA",
    homepage="https://huggingface.co/datasets/ibm-research/FailureSensorIQ",
    version=f"Hugging Face dataset revision {_FSIQ_REVISION}",
    licence="Apache-2.0",
    citation="Constantinides, C., Patel, D., Lin, S., Guerrero, C., Patil, S. D., Kalagnanam, J. (2025). "
             "FailureSensorIQ: A Multi-Choice QA Dataset for Understanding Sensor Relationships and Failure "
             "Modes. NeurIPS 2025 Datasets and Benchmarks Track. https://arxiv.org/abs/2506.03278",
    files=(
        RawFile("all.jsonl",
                f"https://huggingface.co/datasets/ibm-research/FailureSensorIQ/resolve/{_FSIQ_REVISION}/"
                "failuresensoriq_standard/all.jsonl",
                "bdc032ab8d73d136372c9ae69276360eb3d85af4d8bfd72ac43bd40d05267898", 1444382),
    ),
)

SOURCES: dict[str, Source] = {s.key: s for s in (MAINTNET, MAINTIE, HDFS, FAILURESENSORIQ)}
