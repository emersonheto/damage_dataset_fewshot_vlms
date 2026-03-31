"""
Test DamageDataset loading and basic functionality.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.damage_dataset import DamageDataset


def test_damage_dataset():
    """Test that DamageDataset loads correctly from CSV files."""
    dataset = DamageDataset(
        root="/Users/emersonherreratolentino/www/laboratorio/dataset/damage_dataset",
        num_shots=16,
        setting="standard",
        seed=1
    )

    print(f"\n✓ Dataset loaded successfully!")
    print(f"  Classes: {dataset.classnames}")
    print(f"  Train samples: {len(dataset.train_x)}")
    print(f"  Val samples: {len(dataset.val)}")
    print(f"  Test samples: {len(dataset.test)}")

    # Verify correct number of classes
    assert len(dataset.classnames) == 6, f"Expected 6 classes, got {len(dataset.classnames)}"
    print(f"\n✓ Correct number of classes: {len(dataset.classnames)}")

    # Verify few-shot sampling
    assert len(dataset.train_x) == 16 * 6, f"Expected 96 train samples (16 shots × 6 classes), got {len(dataset.train_x)}"
    print(f"✓ Few-shot sampling correct: {len(dataset.train_x)} train samples")

    # Verify custom prompts
    assert dataset.template is None, "Template should be None for DamageDataset"
    assert dataset.custom_prompts is not None, "Custom prompts should be defined"
    print(f"✓ Custom prompts configured correctly")

    print(f"\n✓✓✓ All tests passed! ✓✓✓\n")


def test_full_dataset():
    """Test that shots=0 uses all data."""
    dataset = DamageDataset(
        root="/Users/emersonherreratolentino/www/laboratorio/dataset/damage_dataset",
        num_shots=0,
        setting="standard",
        seed=1
    )

    print(f"\n✓ Full dataset loaded successfully!")
    print(f"  Train samples: {len(dataset.train_x)}")
    print(f"  Val samples: {len(dataset.val)}")
    print(f"  Test samples: {len(dataset.test)}")

    # With shots=0, should use all training data
    assert len(dataset.train_x) > 1000, f"Expected >1000 train samples with shots=0, got {len(dataset.train_x)}"
    print(f"✓ Full dataset mode works: {len(dataset.train_x)} train samples")


if __name__ == '__main__':
    print("=" * 60)
    print("Testing DamageDataset")
    print("=" * 60)

    try:
        test_damage_dataset()
        test_full_dataset()
    except Exception as e:
        print(f"\n✗✗✗ Test failed: {e} ✗✗✗\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)
