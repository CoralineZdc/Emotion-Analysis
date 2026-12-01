"""Preprocessing utilities for continuous emotion datasets (VAD)."""

import argparse
import json
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from dateutil import parser
import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image
import torch
from tqdm import tqdm

from src.utils import crop_bbox, image_to_pixel_string, compute_range_agnostic_bins, get_project_root
from models.cascaded import load_cascaded_pipeline



CHILD_AGE_STATE_DICT_PATH = get_project_root() / "models/age/child_model.pth"
GENERAL_AGE_STATE_DICT_PATH = get_project_root() / "models/age/general_model.pth"

@dataclass
class VADSample:
    """Standardized representation of a single processed sample."""
    name: str
    valence: float
    arousal: float
    dominance: Optional[float]
    pixels: str
    group_id: Optional[str] = None
    age: Optional[str] = None

    def to_dict(self) -> Dict[str, Union[str, float]]:
        """Converts the VADSample instance to a dictionary for CSV export."""
        data = {
            "name": self.name,
            "Valence": self.valence,
            "Arousal": self.arousal,
        }
        if self.dominance is not None:
            data["Dominance"] = self.dominance
        data["pixels"] = self.pixels
        return data


class PreprocessDataset(ABC):
    """Abstract Base Class for continuous emotion dataset preprocessing."""

    def __init__(
        self,
        dataset_name: str,
        data_dir: Union[str, Path],
        output_dir: Union[str, Path],
        target_size: Tuple[int, int] = (112, 112),
        split_ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
        min_confidence: float = 0.5,
        margin: float = 0.15,
        seed: int = 42,
        target_age: Optional[str] = None,
        resplit: bool = True
    ):
        self.dataset_name = dataset_name.lower()
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.target_size = target_size
        self.split_ratios = split_ratios
        self.min_confidence = min_confidence
        self.margin = margin
        self.seed = seed
        self.resplit = resplit
        self.target_age = target_age.strip().lower() if target_age else None

        self._face_detector = None 
        self._age_estimator = None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        random.seed(self.seed)


    def __enter__(self):
        return self


    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


    @property
    def face_detector(self):
        """Lazily initializes and returns a MediaPipe face detector."""
        if self._face_detector is None:
            self._face_detector = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=self.min_confidence
            )
        return self._face_detector

    def get_age_estimator(self):
        """Lazily initializes and returns a cascaded age estimator."""
        if self._age_estimator is None:
            if GENERAL_AGE_STATE_DICT_PATH is None or CHILD_AGE_STATE_DICT_PATH is None:
                raise ValueError("State dict paths for age models are not set.")
            self._age_estimator, _ = load_cascaded_pipeline(
                general_path=GENERAL_AGE_STATE_DICT_PATH,
                child_path=CHILD_AGE_STATE_DICT_PATH,
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
        return self._age_estimator

    def extract_face_crop(
            self,
            image: Image.Image,
            fallback_ratio: Optional[float] = 0.35
    ) -> Image.Image:
        """
        Extract a face crop from an image using MediaPipe, with optional fallback.
        
        Args:
            image: The input image.
            fallback_ratio: The ratio of the image height to use as a fallback crop.

        Returns:
            The cropped face image.
        """
        img_rgb = np.array(image.convert("RGB"))
        h_img, w_img, _ = img_rgb.shape

        results = self.face_detector.process(img_rgb)
        if results.detections:
            detection = max(results.detections, key=lambda d: d.score[0])
            bbox = detection.location_data.relative_bounding_box

            x_min, y_min = int(bbox.xmin * w_img), int(bbox.ymin * h_img)
            w, h = int(bbox.width * w_img), int(bbox.height * h_img)

            dw, dh = int(w * self.margin), int(h * self.margin)
            x1, y1 = max(0, x_min - dw), max(0, y_min - dh)
            x2, y2 = min(w_img, x_min + w + dw), min(h_img, y_min + h + dh)

            if x2 > x1 and y2 > y1:
                return image.crop((x1, y1, x2, y2))
             
        if fallback_ratio is not None:
            head_h = max(1, int(h_img * fallback_ratio))
            return image.crop((0, 0, w_img, head_h))

        return image



    def predict_age(self, img_input: Union[Image.Image, np.ndarray], children_age_range: Tuple[float, float] = (0.0, 18.0)) -> Optional[str]:
        """Placeholder for age prediction; can be overridden in subclasses."""
        estimator = self.get_age_estimator()
        if estimator is None:
            return None

        if not isinstance(img_input, Image.Image):
            img_input = Image.fromarray(np.asarray(img_input, dtype=np.uint8))

        gray_img = img_input.convert("L")
        if self.target_size is not None:
            gray_img = gray_img.resize(self.target_size, Image.Resampling.BILINEAR)
        arr = np.array(gray_img, dtype=np.float32) / 255.0

        device = next(estimator.parameters()).device
        input_tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float().to(device)
        with torch.no_grad():
            predicted_age = estimator(input_tensor).item()

        is_child = children_age_range[0] <= predicted_age <= children_age_range[1]
    #    print(f"[{self.dataset_name.upper()}] Predicted age: {predicted_age:.2f} -> {'child' if is_child else 'adult'}", end="\r")
        return "child" if is_child else "adult"


    @abstractmethod
    def crop_sample(self, raw_source: Union[Path, Image.Image, np.ndarray], **kwargs) -> Image.Image:
        """Dataset-specific face/subject cropping strategy."""
        pass


    @abstractmethod
    def parse_samples(self) -> Dict[str, List[VADSample]]:
        """Parses raw dataset metadata and returns samples mapped by split name.
        
        Returns:
            Dict[str, List[VADSample]]: e.g., {"all": [...]} or {"train": [...], "val": [...]}
        """
        pass


    def split_dataset(
            self, samples: List[VADSample]
        ) -> Dict[str, List[VADSample]]:
        """
        Splits samples into train/val/test with scale-agnostic VAD/VA stratification and group leakage prevention.
        
        Args:
            samples (List[VADSample]): The list of samples to split.
            
        Returns:
            Dict[str, List[VADSample]]: A dictionary with the split samples.
        """
        train_r, val_r, test_r = self.split_ratios
        if not np.isclose(train_r + val_r + test_r, 1.0):
            raise ValueError("Split ratios must sum up to 1.0")

        rng = random.Random(self.seed)

        has_dominance = any(s.dominance is not None for s in samples)
        n_bins = 3 if has_dominance else 4

        # Group-based splitting to prevent leakage if group_id is present
        if any(s.group_id is not None for s in samples):
            groups: Dict[str, List[VADSample]] = {}
            for s in samples:
                gid = s.group_id if s.group_id is not None else s.name
                groups.setdefault(gid, []).append(s)

            group_ids = list(groups.keys())

            # Determine stratification bins based on mean VAD values per group
            mean_v = np.array([np.mean([s.valence for s in groups[gid]]) for gid in group_ids])
            mean_a = np.array([np.mean([s.arousal for s in groups[gid]]) for gid in group_ids])

            v_bins = compute_range_agnostic_bins(mean_v, n_bins=n_bins)
            a_bins = compute_range_agnostic_bins(mean_a, n_bins=n_bins)

            if has_dominance:
                mean_d = np.array([
                    np.mean([s.dominance for s in groups[gid] if s.dominance is not None])
                    for gid in group_ids
                ])
                d_bins = compute_range_agnostic_bins(mean_d, n_bins=n_bins)
                strata_keys = [f"{vb}_{ab}_{db}" for vb, ab, db in zip(v_bins, a_bins, d_bins)]
            else:
                strata_keys = [f"{vb}_{ab}" for vb, ab in zip(v_bins, a_bins)]

            # Map each group to its stratum
            strata_map: Dict[str, List[Tuple[str, int]]] = {}
            for gid, stratum in zip(group_ids, strata_keys):
                strata_map.setdefault(stratum, []).append((gid, len(groups[gid])))

            splits: Dict[str, List[VADSample]] = {"train": [], "val": [], "test": []}

            # Split the groups into train, val, and test sets
            for stratum, g_list in strata_map.items():
                rng.shuffle(g_list)
                tot_stratum_samples = sum(count for _, count in g_list)
                target_train = tot_stratum_samples * train_r
                target_val = tot_stratum_samples * val_r

                curr_train, curr_val = 0, 0
                for gid, count in g_list:
                    if curr_train < target_train:
                        splits["train"].extend(groups[gid])
                        curr_train += count
                    elif curr_val < target_val:
                        splits["val"].extend(groups[gid])
                        curr_val += count
                    else:
                        splits["test"].extend(groups[gid])

            return splits

        # Standard sample-level stratified split
        v_vals = np.array([s.valence for s in samples])
        a_vals = np.array([s.arousal for s in samples])

        v_bins = compute_range_agnostic_bins(v_vals, n_bins=n_bins)
        a_bins = compute_range_agnostic_bins(a_vals, n_bins=n_bins)

        if has_dominance:
            d_vals = np.array([s.dominance if s.dominance is not None else 0.0 for s in samples])
            d_bins = compute_range_agnostic_bins(d_vals, n_bins=n_bins)
            strata_keys = [f"{vb}_{ab}_{db}" for vb, ab, db in zip(v_bins, a_bins, d_bins)]
        else:
            strata_keys = [f"{vb}_{ab}" for vb, ab in zip(v_bins, a_bins)]

        strata_map: Dict[str, List[VADSample]] = {}
        for s, stratum in zip(samples, strata_keys):
            strata_map.setdefault(stratum, []).append(s)

        splits: Dict[str, List[VADSample]] = {"train": [], "val": [], "test": []}

        for stratum, s_list in strata_map.items():
            rng.shuffle(s_list)
            n_tot = len(s_list)
            n_tr = int(n_tot * train_r)
            n_va = int(n_tot * val_r)

            splits["train"].extend(s_list[:n_tr])
            splits["val"].extend(s_list[n_tr : n_tr + n_va])
            splits["test"].extend(s_list[n_tr + n_va :])

        return splits


    def save_split_csv(self, samples: List[VADSample], split_name: str) -> None:
        """Exports processed split samples to CSV."""
        if not samples:
            print(f"[{self.dataset_name.upper()}] Warning: Split '{split_name}' is empty.")
            return

        rows = []
        for idx, sample in enumerate(samples):
            row = {
                "name": sample.name if sample.name else f"{split_name}_{idx}",
                "Valence": sample.valence,
                "Arousal": sample.arousal,
            }
            if sample.dominance is not None:
                row["Dominance"] = sample.dominance
            row["pixels"] = sample.pixels
            rows.append(row)

        df = pd.DataFrame(rows)

        if self.target_age:
            age_suffix = "child" if self.target_age == "child" else self.target_age
            filename = f"{split_name}-{self.dataset_name}-{age_suffix}.csv"
        else:
            filename = f"{split_name}-{self.dataset_name}.csv"

        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False)
        print(f"[{self.dataset_name.upper()}] Saved {split_name:<5} split ({len(df):>6} samples) -> {output_path}")


    def close(self) -> None:
        """Closes any resources (e.g., MediaPipe face detector)."""
        if self._face_detector is not None:
            self._face_detector.close()
            self._face_detector = None


    def process(self) -> None:
        """Template Method executing the end-to-end preprocessing pipeline."""
        print(f"\n--- Starting Processing for {self.dataset_name.upper()} ---")
        try:
            parsed_dict = self.parse_samples()
            total_samples = sum(len(v) for v in parsed_dict.values())
            print(f"[{self.dataset_name.upper()}] Parsed {total_samples} valid samples.")

            if self.resplit or "all" not in parsed_dict:
                all_samples = []
                for sample_list in parsed_dict.values():
                    all_samples.extend(sample_list)
                splits = self.split_dataset(all_samples)
            else:
                splits = parsed_dict  # Already split

            for split_name, split_samples in splits.items():
                self.save_split_csv(split_samples, split_name)
        finally:
            self.close()
            print(f"--- Finished Processing for {self.dataset_name.upper()} ---\n")



class PreprocessAFEW(PreprocessDataset):
    """Preprocessor for the AFEW-VA video dataset."""

    def __init__(
        self,
        data_dir: Union[str, Path] = "../Data/VA/AFEW-VA",
        output_dir: Union[str, Path] = "./data",
        target_size: Tuple[int, int] = (112, 112),
        split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        min_confidence: float = 0.5,
        margin: float = 0.15,
        seed: int = 42,
        target_age: Optional[str] = None,
        resplit: bool = True
    ):
        super().__init__(
            "afew",
            data_dir=data_dir,
            output_dir=output_dir,
            target_size=target_size,
            split_ratios=split_ratios,
            min_confidence=min_confidence,
            margin=margin,
            seed=seed,
            target_age=target_age,
            resplit=resplit
        )


    def crop_sample(self, raw_source: Image.Image) -> Image.Image:
        """Crops a single frame using MediaPipe face detection with margin and fallback."""
        return self.extract_face_crop(raw_source, fallback_ratio=None)
    

    def parse_samples(self) -> Dict[str, List[VADSample]]:
        video_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        all_samples: List[VADSample] = []

        for video_dir in tqdm(video_dirs, desc="[AFEW] Parsing frames"):
            json_files = list(video_dir.glob("*.json"))
            if not json_files:
                continue

            with open(json_files[0], "r", encoding="utf-8") as f:
                meta = json.load(f)

            for frame_id, frame_info in meta.get("frames", {}).items():
                img_path = video_dir / f"{frame_id}.png"
                if not img_path.exists():
                    img_path = video_dir / f"{frame_id}.jpg"
                    if not img_path.exists():
                        continue

                age_val = None
                with Image.open(img_path) as img:
                    cropped_img = self.crop_sample(img)
                    pixel_str = image_to_pixel_string(cropped_img)
                    if self.target_age:
                        age_val = self.predict_age(img_input=cropped_img)
                        if age_val and age_val.lower() != self.target_age:
                            continue

                all_samples.append(
                    VADSample(
                        name=f"{video_dir.name}_{frame_id}",
                        valence=float(frame_info["valence"]),
                        arousal=float(frame_info["arousal"]),
                        dominance=None,
                        pixels=pixel_str,
                        group_id=video_dir.name,  # Assign video name as group_id
                        age=age_val if self.target_age else None
                    )
                )
        return {"all": all_samples}
    

class PreprocessEMOTIC(PreprocessDataset):
    """Preprocessor for the EMOTIC VAD dataset."""

    def __init__(
        self,
        data_dir: Union[str, Path] = "../Data/VAD/EMOTIC",
        output_dir: Union[str, Path] = "./data",
        split_ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
        target_size: Tuple[int, int] = (112, 112),
        include_extra: bool = False,
        min_confidence: float = 0.5,
        margin: float = 0.15,
        seed: int = 42,
        target_age: Optional[str] = None,
        resplit: bool = True,
    ):
        super().__init__(
            "emotic", 
            data_dir=data_dir, 
            output_dir=output_dir, 
            target_size=target_size, 
            split_ratios=split_ratios, 
            min_confidence=min_confidence,
            margin=margin,
            seed=seed,
            target_age=target_age,
            resplit=resplit
        )
        self.include_extra = include_extra
        self.annots_dir = self.data_dir / "annots_arrs"
        self.img_arrs_dir = self.data_dir / "img_arrs"


    def crop_sample(
        self, 
        raw_source: Union[Image.Image, np.ndarray], 
        bbox: Optional[Tuple[float, float, float, float]] = None
    ) -> Image.Image:
        """Crops the body bounding box from the image and then applies face detection for final cropping."""
        if not isinstance(raw_source, Image.Image):
            img = Image.fromarray(np.asarray(raw_source, dtype=np.uint8))
        else:
            img = raw_source

        if bbox is not None:
            x_min, y_min, x_max, y_max = bbox
            w, h = img.size
            x1, x2 = max(0, int(x_min)), min(w, int(x_max))
            y1, y2 = max(0, int(y_min)), min(h, int(y_max))

            if x2 > x1 and y2 > y1:
                body_crop = img.crop((x1, y1, x2, y2))
            else:
                body_crop = img
        else:
            body_crop = img

        return self.extract_face_crop(body_crop)


    def parse_samples(self) -> Dict[str, List[VADSample]]:
        """Parses EMOTIC metadata adhering to official split files."""
        splits_map = {
            "train": ["annot_arrs_train.csv"],
            "val": ["annot_arrs_val.csv"],
            "test": ["annot_arrs_test.csv"],
        }
        if self.include_extra:
            splits_map["train"].append("annot_arrs_extra_train.csv")

        parsed_splits: Dict[str, List[VADSample]] = {}

        for split_key, csv_filenames in splits_map.items():
            split_samples = []
            for csv_name in csv_filenames:
                csv_path = self.annots_dir / csv_name
                if csv_path.exists():
                    split_samples.extend(self._parse_emotic_csv(csv_path))
            parsed_splits[split_key] = split_samples

        return parsed_splits


    def _load_array_cache(self, file_path: Path) -> Optional[np.ndarray]:
        """Loads a numpy array from disk with error handling."""
        if not file_path.exists():
            return None
        try:
            return np.load(str(file_path), allow_pickle=True)
        except Exception:
            return None


    def _find_raw_image(self, filename: str) -> Optional[Path]:
        """Searches recursively for a raw image file in the dataset directory."""
        matches = list(self.data_dir.glob(f"**/{filename}"))
        return matches[0] if matches else None


    def _parse_emotic_csv(self, csv_file: Path) -> List[VADSample]:
        """Parse a single EMOTIC CSV file and return a list of VADSample instances."""
        df = pd.read_csv(csv_file)

        if "Crop_name" in df.columns:
            df["crop_file_idx"] = df.groupby("Crop_name").cumcount()
        if "Arr_name" in df.columns:
            df["arr_file_idx"] = df.groupby("Arr_name").cumcount()

        array_cache: Dict[str, Optional[np.ndarray]] = {}
        samples: List[VADSample] = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"[EMOTIC] {csv_file.name}"):

            age_val = str(row["Age"]).strip().lower() if "Age" in row and pd.notna(row["Age"]) else None
            age_val = "child" if age_val == "kid" else age_val  # Normalize to 'child' for consistency
            if self.target_age and age_val != (self.target_age):
                continue

            # Validate VAD values
            v_val, a_val, d_val = row["Valence"], row["Arousal"], row["Dominance"]
            if not (np.isfinite(v_val) and np.isfinite(a_val) and np.isfinite(d_val)):
                continue

            pixel_str = None
            bbox = (row["X_min"], row["Y_min"], row["X_max"], row["Y_max"])
            group_id = str(row["Filename"]) if "Filename" in row and pd.notna(row["Filename"]) else None

            # Strategy 1: Pre-cropped numpy array
            if "Crop_name" in row and pd.notna(row["Crop_name"]):
                crop_file = str(row["Crop_name"])
                if crop_file not in array_cache:
                    array_cache[crop_file] = self._load_array_cache(self.img_arrs_dir / crop_file)

                crops = array_cache[crop_file]
                if crops is not None and row["crop_file_idx"] < len(crops):
                    cropped_img = crops[row["crop_file_idx"]]

            # Strategy 2: Full image numpy array + Bounding Box
            if cropped_img is None and "Arr_name" in row and pd.notna(row["Arr_name"]):
                arr_file = str(row["Arr_name"])
                if arr_file not in array_cache:
                    array_cache[arr_file] = self._load_array_cache(self.img_arrs_dir / arr_file)

                arrs = array_cache[arr_file]
                if arrs is not None and row["arr_file_idx"] < len(arrs):
                    cropped_img = self.crop_sample(arrs[row["arr_file_idx"]], bbox=bbox)

            # Strategy 3: Raw image file on disk + Bounding Box
            if cropped_img is None and "Filename" in row and pd.notna(row["Filename"]):
                raw_path = self._find_raw_image(str(row["Filename"]))
                if raw_path and raw_path.exists():
                    try:
                        with Image.open(raw_path) as raw_img:
                            cropped_img = self.crop_sample(raw_img, bbox=bbox)
                    except Exception:
                        pass
 
            if cropped_img is not None:
                pixel_str = image_to_pixel_string(cropped_img)
                samples.append(
                    VADSample(
                        group_id=group_id,
                        name=f"{row['Filename']}_{idx}",
                        valence=float(v_val),
                        arousal=float(a_val),
                        dominance=float(d_val),
                        pixels=pixel_str,
                        age=age_val
                    )
                )

        return samples



class PreprocessHECO(PreprocessDataset):
    """Preprocessor for the HECO dataset with body crop and face detection."""

    def __init__(
        self,
        data_dir: Union[str, Path] = "../Data/VAD/HECO",
        output_dir: Union[str, Path] = "./data",
        split_ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
        target_size: Tuple[int, int] = (112, 112),
        min_confidence: float = 0.4,
        margin: float = 0.15,
        seed: int = 42,
        target_age: Optional[str] = None,
        resplit: bool = True
    ):
        super().__init__(
            "heco",
            data_dir=data_dir,
            output_dir=output_dir,
            target_size=target_size,
            split_ratios=split_ratios,
            min_confidence=min_confidence,
            margin=margin,
            seed=seed,
            target_age=target_age,
            resplit=resplit
        )
        self.data_dir = self.data_dir
        self.images_dir = self.data_dir / "Data"
        self.labels_file = self.data_dir / "Labels" / "HECO_Labels.csv"

    def crop_sample(
        self, 
        raw_source: Union[Image.Image, np.ndarray], 
        bbox: Optional[Tuple[float, float, float, float]] = None
    ) -> Image.Image:
        """Crops the body bounding box, then detects and crops the face inside it via base class."""
        if not isinstance(raw_source, Image.Image):
            img = Image.fromarray(np.asarray(raw_source, dtype=np.uint8))
        else:
            img = raw_source

        if bbox is not None:
            x_min, y_min, x_max, y_max = bbox
            w, h = img.size
            x1, x2 = max(0, int(x_min)), min(w, int(x_max))
            y1, y2 = max(0, int(y_min)), min(h, int(y_max))

            if x2 > x1 and y2 > y1:
                body_crop = img.crop((x1, y1, x2, y2))
            else:
                body_crop = img
        else:
            body_crop = img

        return self.extract_face_crop(body_crop, fallback_ratio=0.35)

    def parse_samples(self) -> Dict[str, List[VADSample]]:
        """Parses HECO metadata and crops corresponding face regions."""
        if not self.labels_file.exists():
            raise FileNotFoundError(f"Labels file not found at {self.labels_file}")

        df = pd.read_csv(self.labels_file)
        samples: List[VADSample] = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="[HECO] Parsing samples"):
            img_name = str(row["Image"])
            img_path = self.images_dir / img_name

            if not img_path.exists():
                continue

            v_val, a_val, d_val = row["Valence"], row["Arousal"], row["Dominance"]
            if not (np.isfinite(v_val) and np.isfinite(a_val) and np.isfinite(d_val)):
                continue

            bbox = (row["xmin"], row["ymin"], row["xmax"], row["ymax"])
            age_val = None

            try:
                with Image.open(img_path) as raw_img:
                    cropped_face = self.crop_sample(raw_img, bbox=bbox)
                    if self.target_age:
                        age_val = self.predict_age(cropped_face)
                        if age_val and age_val.lower() != self.target_age:
                            continue
                    pixel_str = image_to_pixel_string(cropped_face)

                samples.append(
                    VADSample(
                        name=f"{Path(img_name).stem}_{idx}",
                        valence=float(v_val),
                        arousal=float(a_val),
                        dominance=float(d_val),
                        pixels= pixel_str,
                        age=age_val if self.target_age else None
                    )
                )
            except Exception:
                continue

        return {"all": samples}


class PreprocessFER(PreprocessDataset):
    """Preprocessor for pre-saved FER CSV datasets (train-fer, val-fer, test-fer)."""

    def __init__(
        self,
        data_dir: Union[str, Path] = "data",
        output_dir: Union[str, Path] = "data",
        target_size: Tuple[int, int] = (224, 224),
        min_confidence: float = 0.5,
        margin: float = 0.15,
        seed: int = 42,
        target_age: Optional[str] = None,
        resplit: bool = False,  # FER is already split into train/val/test CSVs
    ):
        super().__init__(
            "fer",
            data_dir=data_dir,
            output_dir=output_dir,
            target_size=target_size,
            split_ratios=(0.6, 0.2, 0.2),  # Ignored if resplit=False
            min_confidence=min_confidence,
            margin=margin,
            seed=seed,
            target_age=target_age,
            resplit=resplit,
        )

    def crop_sample(self, raw_source: Image.Image) -> Image.Image:
        """Crops face using MediaPipe face detection."""
        return self.extract_face_crop(raw_source, fallback_ratio=0.35)

    def parse_samples(self) -> Dict[str, List[VADSample]]:
        """Parses pre-existing split CSV files (train-fer, val-fer, test-fer)."""
        split_files = {
            "train": self.data_dir / "train-fer.csv",
            "val": self.data_dir / "val-fer.csv",
            "test": self.data_dir / "test-fer.csv",
        }

        parsed_splits: Dict[str, List[VADSample]] = {}

        for split_name, csv_path in split_files.items():
            if not csv_path.exists():
                print(f"[FER] Warning: Split file not found: {csv_path}")
                continue

            df = pd.read_csv(csv_path)
            samples: List[VADSample] = []

            for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"[FER] Parsing {split_name}"):
                v_val, a_val = row["Valence"], row["Arousal"]
                d_val = row["Dominance"] if "Dominance" in row and np.isfinite(row["Dominance"]) else None
                
                if not (np.isfinite(v_val) and np.isfinite(a_val)):
                    continue

                # Reconstruct image from the pixel string column
                pixel_vals = np.array([int(p) for p in str(row["pixels"]).split()], dtype=np.uint8)
                
                # Determine original image dimension (FER is typically 48x48)
                side_len = int(np.sqrt(len(pixel_vals)))
                img_arr = pixel_vals.reshape((side_len, side_len))
                img = Image.fromarray(img_arr)

                # Crop face or resize
                cropped_img = self.crop_sample(img)

                # Predict age if target_age is specified
                age_val = None
                if self.target_age:
                    age_val = self.predict_age(img_input=cropped_img)
                    if age_val != self.target_age:
                        continue  # Filter out if age doesn't match target

                pixel_str = image_to_pixel_string(cropped_img, self.target_size)

                samples.append(
                    VADSample(
                        name=f"fer_{split_name}_{idx}",
                        valence=float(v_val),
                        arousal=float(a_val),
                        dominance=float(d_val) if d_val is not None else 0.0,
                        pixels=pixel_str,
                        age=age_val
                    )
                )

            parsed_splits[split_name] = samples

        return parsed_splits

class DatasetFuser:
    """Fuses multiple preprocessed VAD dataset splits with outlier-trimmed [-1, 1] normalization."""

    VAD_COLUMNS = ("Valence", "Arousal", "Dominance")

    def __init__(
        self,
        data_dir: Union[str, Path] = "./data",
        output_dir: Union[str, Path] = "./data",
        splits: List[str] = ["train", "val", "test"],
        source_datasets: List[str] = ["emotic", "heco", "fer"],
        target_age: Optional[str] = "child",
        normalize: bool = True,
        trim_k: int = 5,
        clip_normalized: bool = True,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.splits = splits
        self.source_datasets = [d.lower() for d in source_datasets]
        self.target_age = target_age.strip().lower() if target_age else None
        self.normalize = normalize
        self.trim_k = max(0, int(trim_k))
        self.clip_normalized = clip_normalized
        self.shuffle = shuffle
        self.seed = seed
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _get_filename(self, split: str, dataset: str) -> str:
        if self.target_age:
            age_suffix = "child" if self.target_age == "child" else self.target_age
            return f"{split}-{dataset}-{age_suffix}.csv"
        return f"{split}-{dataset}.csv"

    @staticmethod
    def _trimmed_min_max(values: np.ndarray, trim_k: int) -> Tuple[float, float]:
        clean = values[np.isfinite(values)]
        if clean.size == 0:
            raise ValueError("No finite values available to compute min/max.")
        sorted_vals = np.sort(clean)
        k = min(trim_k, (sorted_vals.size - 1) // 2)
        trimmed = sorted_vals[k : sorted_vals.size - k] if k > 0 else sorted_vals
        return float(trimmed[0]), float(trimmed[-1])

    def _filter_in_bounds(
        self, df: pd.DataFrame, bounds: Dict[str, Tuple[float, float]], dataset: str, split: str
    ) -> pd.DataFrame:
        if not bounds:
            return df

        initial_len = len(df)
        keep_mask = pd.Series(True, index=df.index)

        for col, (low, high) in bounds.items():
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors="coerce")
            col_mask = vals.notna() & np.isfinite(vals) & (vals >= low) & (vals <= high)
            keep_mask &= col_mask

        filtered_df = df.loc[keep_mask].copy()
        dropped_count = initial_len - len(filtered_df)
        if dropped_count > 0:
            print(
                f"[FUSER] {dataset.upper()} ({split}): Dropped {dropped_count} / {initial_len} "
                f"out-of-bounds rows."
            )
        return filtered_df

    def _scale_to_minus_one_one(
        self, series: pd.Series, min_val: float, max_val: float
    ) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce").astype(np.float64)
        if np.isclose(max_val, min_val):
            scaled = pd.Series(np.zeros(len(s), dtype=np.float64), index=s.index)
        else:
            scaled = 2.0 * (s - min_val) / (max_val - min_val) - 1.0
        if self.clip_normalized:
            scaled = scaled.clip(-1.0, 1.0)
        return scaled

    def _load_dataset_splits(self, dataset: str) -> Dict[str, pd.DataFrame]:
        loaded: Dict[str, pd.DataFrame] = {}
        for split in self.splits:
            filename = self._get_filename(split, dataset)
            path = self.data_dir / filename
            if path.exists():
                loaded[split] = pd.read_csv(path)
            else:
                print(f"[FUSER] Warning: Missing file {path}, skipping split '{split}' for '{dataset}'.")
        return loaded

    def _compute_dataset_bounds(
        self, split_dfs: Dict[str, pd.DataFrame], dataset: str
    ) -> Dict[str, Tuple[float, float]]:
        bounds: Dict[str, Tuple[float, float]] = {}
        if not split_dfs:
            return bounds

        all_df = pd.concat(split_dfs.values(), ignore_index=True)
        for col in self.VAD_COLUMNS:
            if col not in all_df.columns:
                continue
            vals = pd.to_numeric(all_df[col], errors="coerce").to_numpy(dtype=np.float64)
            if np.any(np.isfinite(vals)):
                low, high = self._trimmed_min_max(vals, self.trim_k)
                bounds[col] = (low, high)
                print(
                    f"[FUSER] {dataset.upper()} {col} trimmed bounds (k={self.trim_k}): "
                    f"[{low:.4f}, {high:.4f}] -> [-1, 1]"
                )
        return bounds

    def fuse_splits(self) -> None:
        print("\n--- Starting Dataset Fusion ---")

        # 1. Load all available splits per dataset and compute trimmed bounds per dataset
        per_dataset_splits: Dict[str, Dict[str, pd.DataFrame]] = {}
        per_dataset_bounds: Dict[str, Dict[str, Tuple[float, float]]] = {}

        for dataset in self.source_datasets:
            dfs = self._load_dataset_splits(dataset)
            per_dataset_splits[dataset] = dfs
            
            if self.normalize:
                per_dataset_bounds[dataset] = self._compute_dataset_bounds(dfs, dataset)

        # 2. Normalize each dataset's split, concatenate across datasets, shuffle, and save
        for split in self.splits:
            split_parts: List[pd.DataFrame] = []

            for dataset in self.source_datasets:
                df_part = per_dataset_splits.get(dataset, {}).get(split)
                if df_part is None or df_part.empty:
                    continue

                df_part = df_part.copy()
                bounds = per_dataset_bounds.get(dataset, {})
                
                df_part = self._filter_in_bounds(df_part, bounds, dataset, split)
                if df_part.empty:
                    continue

                if self.normalize:
                    for col, (low, high) in per_dataset_bounds.get(dataset, {}).items():
                        if col in df_part.columns:
                            df_part[col] = self._scale_to_minus_one_one(df_part[col], low, high)

                split_parts.append(df_part)

            if not split_parts:
                print(f"[FUSER] Warning: No rows available for split '{split}'. Skipping.")
                continue

            fused_df = pd.concat(split_parts, ignore_index=True)
            if self.shuffle:
                fused_df = fused_df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)

            out_path = self.output_dir / f"{split}-fused.csv"
            fused_df.to_csv(out_path, index=False)
            print(f"[FUSER] Saved {split:<5} split ({len(fused_df):>6} samples) -> {out_path}")

        print("--- Finished Dataset Fusion ---\n")


def main():
    parser = argparse.ArgumentParser(description="Preprocess continuous VAD emotion datasets.")
    parser.add_argument("--dataset", type=str, required=True, choices=["afew", "emotic", "heco", "fer", "fused", "all"], help="Dataset to preprocess")
    parser.add_argument("--data_dir", type=str, default=None, help="Root path to input dataset directory")
    parser.add_argument("--output_dir", type=str, default="./data", help="Path to output processed CSVs")
    parser.add_argument("--image_size", type=int, default=112, help="Output image size (width & height)")
    parser.add_argument("--target_age", type=str, default=None, choices=["child", "adult"], help="Filter samples by target age group")
    parser.add_argument("--include_extra", action="store_true", help="Include EMOTIC extra training data")
    parser.add_argument("--no_resplit", action="store_true", help="Disable forced-resplitting of dataset and retain original splits if available")
    parser.add_argument("--trim_k", type=int, default=5, help="Number of min/max outliers to omit per end when computing bounds")
    parser.add_argument("--no_normalize", action="store_true", help="Disable scaling VAD columns to [-1, 1] during fusion")
    args = parser.parse_args()

    size = (args.image_size, args.image_size)

    DATASET_REGISTRY = {
        "afew": [PreprocessAFEW, "../Data/VA/AFEW-VA"],
        "emotic": [PreprocessEMOTIC, "../Data/VAD/EMOTIC"],
        "heco": [PreprocessHECO, "../Data/VAD/HECO"],
        "fer": [PreprocessFER, "./data"],
    }

    if args.dataset == "all":
        for dataset_name, data in DATASET_REGISTRY.items():
            processor_cls, data_dir = data
            dir_to_use = args.data_dir if args.data_dir else data_dir
            processor = processor_cls(
                data_dir=dir_to_use,
                output_dir=args.output_dir,
                target_size=size,
                target_age=args.target_age,
                resplit=not args.no_resplit
            )
            processor.process()
    elif args.dataset in DATASET_REGISTRY.keys():
        processor_cls, data_dir = DATASET_REGISTRY[args.dataset]
        dir_to_use = args.data_dir if args.data_dir else data_dir
        processor = processor_cls(
            data_dir=dir_to_use,
            output_dir=args.output_dir,
            target_size=size,
            target_age=args.target_age,
            resplit=not args.no_resplit
        )
        processor.process()
    elif args.dataset == "fused":
        fuser = DatasetFuser(
            data_dir=args.output_dir,
            output_dir=args.output_dir,
            splits=["train", "val", "test"],
            source_datasets=["emotic-child", "heco-child", "fer-child"], # Customize your source datasets here if needed
            target_age=args.target_age,
            shuffle=True,
            seed=42
        )
        fuser.fuse_splits()
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")


        

if __name__ == "__main__":
    main()