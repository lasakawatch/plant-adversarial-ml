from __future__ import annotations

import json
from pathlib import Path

import requests


REFERENCES = [
    {
        "key": "luo2021",
        "year": 2021,
        "doi": "10.3390/app11041878",
        "title": "A Study of Adversarial Attacks and Detection on Deep Learning-Based Plant Disease Identification",
        "url": "https://mdpi-res.com/d_attachment/applsci/applsci-11-01878/article_deploy/applsci-11-01878.pdf",
        "file": "Luo_2021_AppliedSciences_adversarial_plant_disease.pdf",
    },
    {
        "key": "you2023",
        "year": 2023,
        "doi": "10.3390/su15021233",
        "title": "Plant Disease Classification and Adversarial Attack Using SimAM-EfficientNet and GP-MI-FGSM",
        "url": "https://mdpi-res.com/d_attachment/sustainability/sustainability-15-01233/article_deploy/sustainability-15-01233.pdf",
        "file": "You_2023_Sustainability_SimAM_EfficientNet_GP_MI_FGSM.pdf",
    },
    {
        "key": "villegas2024",
        "year": 2024,
        "doi": "10.3390/bdcc8010008",
        "title": "Evaluating the Robustness of Deep Learning Models against Adversarial Attacks: An Analysis with FGSM, PGD and CW",
        "url": "https://zenodo.org/records/11382262/files/BDCC-08-00008.pdf?download=1",
        "file": "VillegasCh_2024_BDCC_FGSM_PGD_CW.pdf",
    },
    {
        "key": "yang2023",
        "year": 2023,
        "doi": "10.3390/pr11041132",
        "title": "Adversarial Training Collaborating Multi-Path Context Feature Aggregation Network for Maize Disease Density Prediction",
        "url": "https://mdpi-res.com/d_attachment/processes/processes-11-01132/article_deploy/processes-11-01132.pdf",
        "file": "Yang_2023_Processes_adversarial_training_maize.pdf",
    },
    {
        "key": "echim2024",
        "year": 2024,
        "doi": "10.5220/0012392900003636",
        "title": "Explainability-Driven Leaf Disease Classification Using Adversarial Training and Knowledge Distillation",
        "url": "https://www.scitepress.org/Papers/2024/123929/123929.pdf",
        "file": "Echim_2024_ICAART_adversarial_training_distillation.pdf",
    },
    {
        "key": "wang2025",
        "year": 2025,
        "doi": "10.3390/rs17040698",
        "title": "Advances in Deep Learning Applications for Plant Disease and Pest Detection: A Review",
        "url": "https://mdpi-res.com/d_attachment/remotesensing/remotesensing-17-00698/article_deploy/remotesensing-17-00698.pdf",
        "file": "Wang_2025_RemoteSensing_review_plant_disease_pest_detection.pdf",
    },
    {
        "key": "shafik2024",
        "year": 2024,
        "doi": "10.1186/s12870-024-04825-y",
        "title": "Using transfer learning-based plant disease classification and detection for sustainable agriculture",
        "url": "https://bmcplantbiol.biomedcentral.com/counter/pdf/10.1186/s12870-024-04825-y.pdf",
        "file": "Shafik_2024_BMCPlantBiology_transfer_learning_plant_disease.pdf",
    },
    {
        "key": "agronomy2022",
        "year": 2022,
        "doi": "10.3390/agronomy12102395",
        "title": "Deep Learning-Based Leaf Disease Detection in Crops Using Images for Agricultural Applications",
        "url": "https://mdpi-res.com/d_attachment/agronomy/agronomy-12-02395/article_deploy/agronomy-12-02395.pdf",
        "file": "Agronomy_2022_leaf_disease_detection_crops.pdf",
    },
    {
        "key": "hughes2015",
        "year": 2015,
        "doi": "arXiv:1511.08060",
        "title": "An open access repository of images on plant health to enable the development of mobile disease diagnostics",
        "url": "https://arxiv.org/pdf/1511.08060",
        "file": "Hughes_Salathe_2015_open_access_repository_plant_health.pdf",
    },
    {
        "key": "mohanty2016",
        "year": 2016,
        "doi": "10.3389/fpls.2016.01419",
        "title": "Using Deep Learning for Image-Based Plant Disease Detection",
        "url": "https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/pdf",
        "file": "Mohanty_2016_Frontiers_using_deep_learning_plant_disease.pdf",
    },
]


def download_pdf(item: dict[str, object], target_dir: Path) -> dict[str, object]:
    target = target_dir / str(item["file"])
    status = {
        "key": item["key"],
        "year": item["year"],
        "doi": item["doi"],
        "title": item["title"],
        "url": item["url"],
        "file": str(target),
        "downloaded": False,
        "valid_pdf": False,
        "bytes": 0,
        "error": "",
    }
    try:
        if not target.exists() or target.stat().st_size < 1024:
            response = requests.get(
                str(item["url"]),
                timeout=120,
                headers={"User-Agent": "Mozilla/5.0 reference-validation"},
            )
            response.raise_for_status()
            target.write_bytes(response.content)

        data = target.read_bytes()
        status["bytes"] = len(data)
        status["downloaded"] = target.exists() and len(data) > 1024
        status["valid_pdf"] = data.startswith(b"%PDF")
    except Exception as exc:  # pragma: no cover - status file captures operational errors.
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    local_dir = repo_root / "referensi Jurnal"
    parent_dir = repo_root.parent / "referensi Jurnal"
    local_dir.mkdir(parents=True, exist_ok=True)
    parent_dir.mkdir(parents=True, exist_ok=True)

    statuses = []
    for item in REFERENCES:
        status = download_pdf(item, local_dir)
        statuses.append(status)
        local_file = Path(status["file"])
        if status["valid_pdf"]:
            # Keep the original top-level folder filled as requested.
            mirror = parent_dir / local_file.name
            if not mirror.exists() or mirror.stat().st_size != local_file.stat().st_size:
                mirror.write_bytes(local_file.read_bytes())
        print(
            f"{status['key']}: downloaded={status['downloaded']} "
            f"valid_pdf={status['valid_pdf']} bytes={status['bytes']}"
        )
        if status["error"]:
            print(f"  error: {status['error']}")

    (local_dir / "reference_validation.json").write_text(
        json.dumps(statuses, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (parent_dir / "reference_validation.json").write_text(
        json.dumps(statuses, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
