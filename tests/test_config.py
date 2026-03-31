"""
Test YAML config loading.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config, merge_configs
import argparse


def test_config_loading():
    """Test that YAML config loads correctly."""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'config', 'datasets.yaml'
    )

    config = load_config(config_path)

    print(f"\n✓ Config loaded from {config_path}")
    print(f"  Datasets in config: {list(config.get('datasets', {}).keys())}")

    assert 'damage_dataset' in config['datasets'], "damage_dataset not found in config"
    assert 'crisis_mmd' in config['datasets'], "crisis_mmd not found in config"
    print(f"✓ Both datasets found in config")

    # Check damage_dataset config
    damage_config = config['datasets']['damage_dataset']
    assert 'classes' in damage_config, "classes not found in damage_dataset config"
    assert len(damage_config['classes']) == 6, f"Expected 6 classes, got {len(damage_config['classes'])}"
    print(f"✓ damage_dataset config correct: {damage_config['classes']}")


def test_config_merge():
    """Test that config merge works correctly."""
    # Create test args
    args = argparse.Namespace(
        shots=16,
        batch_size=32,
        lr=None,  # Not set
        device='mps'
    )

    config = {
        'shots': 2,
        'batch_size': 8,
        'lr': 1e-3,
        'mode': 'twostage'
    }

    merged = merge_configs(args, config)

    print(f"\n✓ Config merge test")
    print(f"  Args override: shots={merged['shots']}, batch_size={merged['batch_size']}")
    print(f"  Config defaults: lr={merged['lr']}, mode={merged['mode']}")

    # Args should override config
    assert merged['shots'] == 16, f"Expected shots=16 (from args), got {merged['shots']}"
    assert merged['batch_size'] == 32, f"Expected batch_size=32 (from args), got {merged['batch_size']}"
    print(f"✓ Args override correctly")

    # Config defaults should be used when arg is None
    assert merged['lr'] == 1e-3, f"Expected lr=1e-3 (from config), got {merged['lr']}"
    assert merged['mode'] == 'twostage', f"Expected mode=twostage (from config), got {merged['mode']}"
    print(f"✓ Config defaults used correctly")


def test_hyperparameters_config():
    """Test hyperparameters config loading."""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'config', 'hyperparameters.yaml'
    )

    config = load_config(config_path)

    print(f"\n✓ Hyperparameters config loaded")
    print(f"  Default backbone: {config.get('defaults', {}).get('backbone')}")
    print(f"  Default shots: {config.get('defaults', {}).get('shots')}")

    assert 'defaults' in config, "defaults section not found"
    assert 'experiments' in config, "experiments section not found"
    print(f"✓ Config structure correct")

    # Check experiments
    assert 'damage_16shot' in config['experiments'], "damage_16shot experiment not found"
    print(f"✓ Experiments defined: {list(config['experiments'].keys())}")


if __name__ == '__main__':
    print("=" * 60)
    print("Testing YAML Configuration System")
    print("=" * 60)

    try:
        test_config_loading()
        test_config_merge()
        test_hyperparameters_config()
        print(f"\n✓✓✓ All config tests passed! ✓✓✓\n")
    except Exception as e:
        print(f"\n✗✗✗ Test failed: {e} ✗✗✗\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)
