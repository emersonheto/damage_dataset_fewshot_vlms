import os
import math
import random
import pandas as pd
from collections import defaultdict

from .utils import Datum, DatasetBase


class DamageDataset(DatasetBase):
    """Damage Dataset for disaster damage classification.

    Dataset with 6 classes:
    - non_damage
    - fires
    - flood
    - damaged_infrastructure
    - damaged_nature
    - human_damage

    Data is loaded from CSV files with columns:
    - label: class name (str)
    - image_path: relative path to image (str)
    - post_text: text description (str, not used)
    - enc_label: encoded label (int, 0-5)
    """

    dataset_dir = 'damage_dataset'

    def __init__(self, root, num_shots, setting="standard", seed=1):
        assert setting in ("standard", "base2new")
        self.dataset_dir = root
        self.csv_dir = root

        # Define custom prompts for each class (indexed, not template-based)
        # This is different from other datasets that use template.format(classname)
        # Set template to a list of prompts (one per class) to maintain compatibility
        self.template = [
            "A photo of no damage, normal scene.",
            "A photo of a fire.",
            "A photo of a flood, water.",
            "A photo of damaged infrastructure.",
            "A photo of damaged nature.",
            "A photo of human damage."
        ]

        # Also keep as dict for internal use if needed
        self.custom_prompts = {
            0: "A photo of no damage, normal scene.",
            1: "A photo of a fire.",
            2: "A photo of a flood, water.",
            3: "A photo of damaged infrastructure.",
            4: "A photo of damaged nature.",
            5: "A photo of human damage."
        }

        # Define class names and their mapping to labels
        self.class_names_list = [
            'non_damage',
            'fires',
            'flood',
            'damaged_infrastructure',
            'damaged_nature',
            'human_damage'
        ]

        # Load data from CSV files
        print(f"Loading DamageDataset from {root}")
        train = self._load_csv('train_data_clean.csv')
        val = self._load_csv('val_data_clean.csv')
        test = self._load_csv('test_data_clean.csv')

        print(f"Loaded {len(train)} train, {len(val)} val, {len(test)} test samples")

        # Generate few-shot splits on-the-fly
        # If num_shots is 0 or None, use all data (no few-shot sampling)
        if num_shots is None or num_shots == 0:
            print(f"Using FULL dataset (no few-shot sampling)")
        else:
            print(f"Creating {num_shots}-shot dataset")
            train = self.generate_fewshot_dataset(train, num_shots=num_shots)
            val = self.generate_fewshot_dataset(val, num_shots=min(num_shots, 4))
            print(f"After few-shot sampling: {len(train)} train, {len(val)} val")

        # Handle base2new split if needed
        if setting == "base2new":
            train, val, test_base, test_new = self._base2new_split(train, val, test)
        else:
            train, val, test_base, test_new = train, val, test, None

        # Initialize parent class
        super().__init__(train_x=train, val=val, test=test_base, test_new=test_new)

        print(f"Number of Train, Val and Test classes = {len(self.classnames)}, {len(self.val_classnames)} and {len(self.test_classnames)}")

    def _load_csv(self, csv_file):
        """Load data from CSV and convert to Datum objects.

        Args:
            csv_file: Name of CSV file (train_data_clean.csv, etc.)

        Returns:
            List of Datum objects
        """
        csv_path = os.path.join(self.csv_dir, csv_file)

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        df = pd.read_csv(csv_path)
        data = []

        for _, row in df.iterrows():
            label = row['label']
            image_path = row['image_path']
            enc_label = row['enc_label']

            # Build absolute path from root + relative path from CSV
            # CSV has: "flood/images/disasters_2017-10-13_14-06-16.jpg"
            # We need to join with root to get full path
            abs_image_path = os.path.join(self.csv_dir, image_path)

            # Verify the image file exists
            if not os.path.exists(abs_image_path):
                print(f"Warning: Image not found: {abs_image_path}")
                continue

            # Create Datum object with relative path (will be joined with data_root in DataLoader)
            datum = Datum(
                impath=image_path,  # Store relative path
                label=int(enc_label),
                domain=0,
                classname=label
            )
            data.append(datum)

        print(f"Loaded {len(data)} valid samples from {csv_file}")
        return data

    def _base2new_split(self, train, val, test):
        """Split data into base and novel classes for base2new setting.

        First half of classes are base, second half are novel.

        Args:
            train: Training data
            val: Validation data
            test: Test data

        Returns:
            train_base, val_base, test_base, test_new
        """
        print("Setup for setting base2new")

        # Get all unique labels
        labels = set()
        for item in train:
            labels.add(item.label)
        labels = list(labels)
        labels.sort()
        n = len(labels)

        # Divide classes into two halves
        m = math.ceil(n / 2)
        base_labels = labels[:m]   # First half
        new_labels = labels[m:]    # Second half

        print(f"Base classes: {base_labels}")
        print(f"Novel classes: {new_labels}")

        # Create relabelers
        base_relabeler = {y: y_new for y_new, y in enumerate(base_labels)}
        new_relabeler = {y: y_new for y_new, y in enumerate(new_labels)}

        # Split datasets
        def split_dataset(data_source, selected_labels, relabeler):
            """Filter and relabel dataset."""
            new_data = []
            for item in data_source:
                if item.label not in selected_labels:
                    continue
                item_new = Datum(
                    impath=item.impath,
                    label=relabeler[item.label],
                    classname=item.classname
                )
                new_data.append(item_new)
            return new_data

        train_base = split_dataset(train, base_labels, base_relabeler)
        val_base = split_dataset(val, base_labels, base_relabeler)
        test_base = split_dataset(test, base_labels, base_relabeler)
        test_new = split_dataset(test, new_labels, new_relabeler)

        return train_base, val_base, test_base, test_new
