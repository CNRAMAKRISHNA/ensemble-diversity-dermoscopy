import pandas as pd

from ensdiv.store import DATA

CLASSES = ["NV", "MEL", "BCC", "BKL", "AK", "SCC", "VASC", "DF"]
IDX = {c: i for i, c in enumerate(CLASSES)}

DERM7PT_MAP = {
    "basal cell carcinoma": "BCC",
    "blue nevus": "NV",
    "clark nevus": "NV",
    "combined nevus": "NV",
    "congenital nevus": "NV",
    "dermal nevus": "NV",
    "recurrent nevus": "NV",
    "reed or spitz nevus": "NV",
    "melanoma": "MEL",
    "melanoma (in situ)": "MEL",
    "melanoma (less than 0.76 mm)": "MEL",
    "melanoma (0.76 to 1.5 mm)": "MEL",
    "melanoma (more than 1.5 mm)": "MEL",
    "melanoma metastasis": "MEL",
    "seborrheic keratosis": "BKL",
    "lentigo": "BKL",
    "dermatofibroma": "DF",
    "vascular lesion": "VASC",
}
PAD_MAP = {"ACK": "AK", "BCC": "BCC", "MEL": "MEL", "NEV": "NV", "SCC": "SCC", "SEK": "BKL"}
HAM_MAP = {"nv": "NV", "mel": "MEL", "bcc": "BCC", "bkl": "BKL", "akiec": "AK", "vasc": "VASC", "df": "DF"}


def isic2019() -> pd.DataFrame:
    root = DATA / "isic2019"
    gt = pd.read_csv(root / "ISIC_2019_Training_GroundTruth.csv")
    gt["dx"] = gt[CLASSES].idxmax(axis=1)
    meta = pd.read_csv(root / "ISIC_2019_Training_Metadata.csv")
    df = gt[["image", "dx"]].merge(meta, on="image", validate="one_to_one")
    df["source"] = df.lesion_id.fillna("ARCHIVE").str.extract(r"^([A-Z]+)")[0]
    df["path"] = [str(root / "images" / f"{i}.jpg") for i in df.image]
    df["y"] = df.dx.map(IDX)
    return df


def isic2018_test() -> pd.DataFrame:
    root = DATA / "isic2018"
    gt = pd.read_csv(DATA / "ham10000" / "ISIC2018_Task3_Test_GroundTruth.tab")
    gt["dx"] = gt.dx.map(HAM_MAP)
    gt["path"] = [str(root / "test_images" / f"{i}.jpg") for i in gt.image_id]
    gt["y"] = gt.dx.map(IDX)
    return gt.rename(columns={"image_id": "image"})


def derm7pt() -> pd.DataFrame:
    root = DATA / "derm7pt" / "release_v0"
    meta = pd.read_csv(root / "meta" / "meta.csv")
    meta["dx"] = meta.diagnosis.map(DERM7PT_MAP)
    meta = meta.dropna(subset=["dx"]).copy()
    meta["path"] = [str(root / "images" / p) for p in meta.derm]
    meta["image"] = meta.derm
    meta["y"] = meta.dx.map(IDX)
    return meta


def ph2() -> pd.DataFrame:
    root = DATA / "ph2" / "PH2Dataset"
    rows = []
    for line in (root / "PH2_dataset.txt").read_text().splitlines():
        parts = [p.strip() for p in line.split("||")]
        if len(parts) > 3 and parts[1].startswith("IMD"):
            name, diag = parts[1], parts[3]
            rows.append({"image": name, "clinical": int(diag)})
    df = pd.DataFrame(rows)
    df["dx"] = df.clinical.map({0: "NV", 1: "NV", 2: "MEL"})
    df["path"] = [str(root / "PH2_Dataset" / i / f"{i}_Dermoscopic_Image" / f"{i}.bmp") for i in df.image]
    df["mask_path"] = [str(root / "PH2_Dataset" / i / f"{i}_lesion" / f"{i}_lesion.bmp") for i in df.image]
    df["y"] = df.dx.map(IDX)
    return df


def pad_ufes() -> pd.DataFrame:
    root = DATA / "pad_ufes_20"
    meta = pd.read_csv(root / "metadata.csv")
    meta["dx"] = meta.diagnostic.map(PAD_MAP)
    lookup = {p.name: p for p in root.glob("imgs_part_*/**/*.png")}
    meta["path"] = [str(lookup[i]) for i in meta.img_id]
    meta["image"] = meta.img_id
    meta["y"] = meta.dx.map(IDX)
    return meta


TABLES = {"isic2019": isic2019, "isic2018_test": isic2018_test, "derm7pt": derm7pt, "ph2": ph2, "pad_ufes": pad_ufes}
