# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Signature verification dataset for YOLO training."""

import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Removed unused imports - using torchvision.transforms directly
from ultralytics.utils import LOGGER


class SignaturePairDataset(Dataset):
    """
    Dataset for signature verification using positive and negative pairs.
    
    Positive pairs: Different signatures from the same person (genuine signatures).
    Negative pairs: Signatures from different people (genuine vs forged, or forged vs forged).
    """

    def __init__(
        self,
        org_path: str,
        forg_path: str,
        img_size=640,
        mode="train",
        transform=None,
        pos_ratio=0.5,
    ):
        """
        Initialize signature pair dataset.

        Args:
            org_path (str): Path to folder containing genuine signatures (full_org).
            forg_path (str): Path to folder containing forged signatures (full_forg).
            img_size (int): Target image size for resizing.
            mode (str): 'train' or 'val'.
            transform: Optional data augmentation transforms.
            pos_ratio (float): Ratio of positive pairs in dataset (0.0-1.0).
        """
        self.org_path = Path(org_path)
        self.forg_path = Path(forg_path)
        self.img_size = img_size
        self.mode = mode
        self.pos_ratio = pos_ratio

        # Load all signature files and group by author
        self.org_signatures = self._load_signatures(self.org_path)
        self.forg_signatures = self._load_signatures(self.forg_path)

        # Extract author IDs
        self.authors = sorted(self.org_signatures.keys())
        
        if len(self.authors) == 0:
            raise ValueError(f"No signatures found in {org_path}")

        LOGGER.info(f"Loaded {len(self.authors)} authors with signatures")

        # Default transforms if not provided
        # Note: We use simple transforms since we're working with signature images directly
        if transform is None:
            import torchvision.transforms as T
            from PIL import Image
            
            if mode == "train":
                # Training: resize + augment + normalize
                self.transform = T.Compose([
                    T.Resize((img_size, img_size)),
                    T.RandomHorizontalFlip(p=0.5),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
            else:
                # Validation: resize + normalize (no augmentation)
                self.transform = T.Compose([
                    T.Resize((img_size, img_size)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
        else:
            self.transform = transform

        # Generate pairs
        self.pairs = self._generate_pairs()
        
        # Validate and filter out invalid file pairs
        self.pairs = self._validate_pairs(self.pairs)

        LOGGER.info(f"Generated {len(self.pairs)} signature pairs "
                   f"({sum(1 for _, _, label in self.pairs if label == 1)} positive, "
                   f"{sum(1 for _, _, label in self.pairs if label == 0)} negative)")

    def _load_signatures(self, path: Path) -> dict:
        """Load signatures and group by author ID."""
        signatures = {}
        for img_file in sorted(path.glob("*.png")):
            # Extract author ID from filename (e.g., original_1_1.png -> author 1)
            parts = img_file.stem.split("_")
            if len(parts) >= 2:
                try:
                    author_id = int(parts[1])
                    if author_id not in signatures:
                        signatures[author_id] = []
                    signatures[author_id].append(img_file)
                except ValueError:
                    continue
        return signatures

    def _generate_pairs(self) -> List[Tuple[Path, Path, int]]:
        """
        Generate positive and negative pairs for training.

        Returns:
            List of (img1_path, img2_path, label) tuples where:
            - label=1: positive pair (same author, both genuine)
            - label=0: negative pair (different authors or genuine vs forged)
        """
        pairs = []

        # Generate positive pairs (same author, different genuine signatures)
        for author_id in self.authors:
            if len(self.org_signatures[author_id]) < 2:
                continue
            
            # Generate positive pairs from the same author's genuine signatures
            org_sigs = self.org_signatures[author_id]
            for i in range(len(org_sigs)):
                for j in range(i + 1, len(org_sigs)):
                    pairs.append((org_sigs[i], org_sigs[j], 1))

        # Generate negative pairs
        # Type 1: Genuine vs Forged (different authors)
        # Type 2: Genuine vs Genuine (different authors)
        # Type 3: Forged vs Forged (different authors)
        
        num_pos = len([p for p in pairs if p[2] == 1])
        num_neg_needed = int(num_pos * (1 - self.pos_ratio) / self.pos_ratio) if self.pos_ratio > 0 else num_pos

        neg_count = 0
        max_iterations = len(self.authors) * 100  # Limit iterations
        
        for _ in range(max_iterations):
            if neg_count >= num_neg_needed:
                break

            # Randomly select two different authors
            if len(self.authors) < 2:
                break
                
            author1, author2 = random.sample(self.authors, 2)

            # Generate negative pairs
            if author1 in self.org_signatures and author2 in self.org_signatures:
                if len(self.org_signatures[author1]) > 0 and len(self.org_signatures[author2]) > 0:
                    sig1 = random.choice(self.org_signatures[author1])
                    sig2 = random.choice(self.org_signatures[author2])
                    pairs.append((sig1, sig2, 0))
                    neg_count += 1

            # Genuine vs Forged
            if author1 in self.org_signatures and author2 in self.forg_signatures:
                if len(self.org_signatures[author1]) > 0 and len(self.forg_signatures[author2]) > 0:
                    sig1 = random.choice(self.org_signatures[author1])
                    sig2 = random.choice(self.forg_signatures[author2])
                    pairs.append((sig1, sig2, 0))
                    neg_count += 1

            # Forged vs Forged
            if author1 in self.forg_signatures and author2 in self.forg_signatures:
                if len(self.forg_signatures[author1]) > 0 and len(self.forg_signatures[author2]) > 0:
                    sig1 = random.choice(self.forg_signatures[author1])
                    sig2 = random.choice(self.forg_signatures[author2])
                    pairs.append((sig1, sig2, 0))
                    neg_count += 1

        # Shuffle pairs
        random.shuffle(pairs)
        return pairs

    def _validate_pairs(self, pairs: List[Tuple[Path, Path, int]]) -> List[Tuple[Path, Path, int]]:
        """
        Validate file pairs and filter out invalid ones.
        
        Args:
            pairs: List of (img1_path, img2_path, label) tuples.
            
        Returns:
            Filtered list of valid pairs.
        """
        valid_pairs = []
        invalid_count = 0
        
        LOGGER.info(f"Validating {len(pairs)} file pairs...")
        
        for idx, (img1_path, img2_path, label) in enumerate(pairs):
            if idx % 5000 == 0 and idx > 0:
                LOGGER.info(f"Validated {idx}/{len(pairs)} pairs ({len(valid_pairs)} valid so far)...")
            
            try:
                # Resolve paths and check if files exist
                img1_path_obj = Path(img1_path).resolve()
                img2_path_obj = Path(img2_path).resolve()
                
                if not img1_path_obj.exists() or not img2_path_obj.exists():
                    invalid_count += 1
                    continue
                
                # Quick test load with PIL (most robust for Windows paths)
                # Actually try to load and decode the image to ensure it's fully readable
                try:
                    from PIL import Image
                    # Try to actually open and load the image (not just verify)
                    img1_test = Image.open(img1_path_obj)
                    img1_test.load()  # Actually load image data (not just verify)
                    img1_test.close()
                    
                    img2_test = Image.open(img2_path_obj)
                    img2_test.load()  # Actually load image data
                    img2_test.close()
                    
                    # Both files are valid and fully readable
                    valid_pairs.append((img1_path, img2_path, label))
                except (OSError, IOError, FileNotFoundError, Exception) as e:
                    # If PIL can't read it, skip this pair
                    # Log first few errors for debugging
                    if invalid_count < 5:
                        LOGGER.debug(f"Skipping invalid pair: {img1_path_obj.name} / {img2_path_obj.name}, error: {type(e).__name__}")
                    invalid_count += 1
                    continue
                    
            except (OSError, IOError, FileNotFoundError, Exception) as e:
                # Any other error, skip this pair
                # Log first few errors for debugging
                if invalid_count < 5:
                    LOGGER.debug(f"Skipping pair due to path error: {e}")
                invalid_count += 1
                continue
        
        if invalid_count > 0:
            LOGGER.warning(f"Filtered out {invalid_count} invalid file pairs during dataset initialization.")
        
        return valid_pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx, retry_count=0):
        """
        Get a signature pair.

        Args:
            idx: Index of the pair to retrieve.
            retry_count: Internal counter to prevent infinite recursion (max 10 retries).

        Returns:
            dict with keys:
                - img1: First signature image tensor
                - img2: Second signature image tensor
                - label: 1 for positive pair, 0 for negative pair
        """
        img1_path, img2_path, label = self.pairs[idx]

        # Load images with error handling
        # Windows path issues: Handle special characters, spaces, and long paths
        try:
            # Convert to Path objects and resolve to absolute paths
            # Use absolute path immediately to avoid relative path issues
            if not isinstance(img1_path, Path):
                img1_path = Path(img1_path)
            if not isinstance(img2_path, Path):
                img2_path = Path(img2_path)
            
            # Try to resolve paths (may fail for invalid paths)
            try:
                img1_path_obj = img1_path.resolve()
                img2_path_obj = img2_path.resolve()
            except (OSError, RuntimeError):
                # If resolve fails, use original path
                img1_path_obj = img1_path
                img2_path_obj = img2_path
            
            # Check if files exist first
            if not img1_path_obj.exists():
                raise FileNotFoundError(f"Image 1 not found: {img1_path_obj}")
            if not img2_path_obj.exists():
                raise FileNotFoundError(f"Image 2 not found: {img2_path_obj}")
            
            # Try loading with PIL first (handles Windows paths better)
            # PIL is more robust with special characters in paths
            try:
                from PIL import Image
                
                # Load with PIL (handles paths with spaces/special chars better)
                img1_pil = Image.open(img1_path_obj).convert('RGB')
                img2_pil = Image.open(img2_path_obj).convert('RGB')
                
                # Convert PIL to numpy array then to BGR for cv2 compatibility
                img1 = cv2.cvtColor(np.array(img1_pil), cv2.COLOR_RGB2BGR)
                img2 = cv2.cvtColor(np.array(img2_pil), cv2.COLOR_RGB2BGR)
                
            except Exception as pil_error:
                # Fallback to cv2.imread if PIL fails
                LOGGER.debug(f"PIL loading failed, trying cv2: {pil_error}")
                try:
                    # Use absolute path string for cv2
                    img1_path_str = str(img1_path_obj)
                    img2_path_str = str(img2_path_obj)
                    
                    img1 = cv2.imread(img1_path_str)
                    img2 = cv2.imread(img2_path_str)
                    
                    if img1 is None or img2 is None:
                        raise ValueError("cv2.imread returned None")
                        
                except Exception as cv2_error:
                    # Last resort: try using np.frombuffer (lower level file reading)
                    try:
                        img1_bytes = img1_path_obj.read_bytes()
                        img1_array = np.frombuffer(img1_bytes, dtype=np.uint8)
                        img1 = cv2.imdecode(img1_array, cv2.IMREAD_COLOR)
                        
                        img2_bytes = img2_path_obj.read_bytes()
                        img2_array = np.frombuffer(img2_bytes, dtype=np.uint8)
                        img2 = cv2.imdecode(img2_array, cv2.IMREAD_COLOR)
                        
                        if img1 is None or img2 is None:
                            raise ValueError("cv2.imdecode returned None")
                    except Exception as decode_error:
                        LOGGER.warning(f"All image loading methods failed for index {idx}: PIL={pil_error}, cv2={cv2_error}, decode={decode_error}")
                        img1 = None
                        img2 = None
            
        except (OSError, FileNotFoundError, Exception) as e:
            LOGGER.warning(f"Error loading images at index {idx}: {e}")
            img1 = None
            img2 = None

        # Fallback to random pair if image loading fails
        # Limit retries to prevent infinite recursion
        if img1 is None or img2 is None:
            if retry_count < 10:
                # Try a random alternative pair
                alt_idx = random.randint(0, len(self.pairs) - 1)
                return self.__getitem__(alt_idx, retry_count=retry_count + 1)
            else:
                # After 10 retries, create a dummy image to prevent crash
                LOGGER.error(f"Failed to load valid images after 10 retries. Creating dummy image.")
                # Create dummy black images
                img1 = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
                img2 = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        # Convert BGR to RGB
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

        # Convert numpy array to PIL Image (required by torchvision transforms)
        from PIL import Image
        img1 = Image.fromarray(img1)
        img2 = Image.fromarray(img2)

        # Apply transforms (torchvision transforms expect PIL Image and return Tensor)
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        else:
            # Fallback: simple conversion if no transform
            img1 = torch.from_numpy(np.array(img1)).permute(2, 0, 1).float() / 255.0
            img2 = torch.from_numpy(np.array(img2)).permute(2, 0, 1).float() / 255.0

        return {
            "img1": img1,
            "img2": img2,
            "label": torch.tensor(label, dtype=torch.float32),
        }

