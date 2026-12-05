import time
import zipfile
from pathlib import Path

from ensdiv import config, store

ZIP = "kaggle_andrewmvd_isic2019.zip"


def _check(root: Path) -> dict:
    official = store.load_json(config.ROOT / "reference" / "isic2019_crc32.json")
    infos = {}
    with zipfile.ZipFile(root / ZIP) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if name in official and "ISIC_2019_Training_Input" in info.filename:
                infos.setdefault(name, info)
        missing = sorted(set(official) - set(infos))
        mismatch = sorted(n for n, i in infos.items() if i.CRC != official[n])
        out = root / "images"
        out.mkdir(exist_ok=True)
        for name, info in infos.items():
            (out / name).write_bytes(z.read(info))
    return {
        "official": len(official),
        "found": len(infos),
        "missing": len(missing),
        "crc_mismatch": len(mismatch),
        "examples": (missing + mismatch)[:10],
    }


def run(cfg, folds: list[int]) -> None:
    started = time.time()
    root = store.DATA / "isic2019"
    folder = store.CACHE / "manifests" / "verify"
    report_path = root / "verification.json"
    report = store.load_json(report_path) if report_path.exists() else None
    verified = report is not None and report["missing"] == 0 and report["crc_mismatch"] == 0
    if verified and store.is_done(folder, config.key("verify", report["official"]), cfg.force):
        print(f"verify: already done {report}")
        return
    if not verified:
        report = _check(root)
        store.save_json(report_path, report)
    print(f"verify: {report}")
    if report["missing"] or report["crc_mismatch"]:
        raise SystemExit("isic2019 verification failed, see data/isic2019/verification.json")
    store.mark_done(
        folder,
        config.key("verify", report["official"]),
        started,
        **{k: report[k] for k in ("official", "found", "missing", "crc_mismatch")},
    )
