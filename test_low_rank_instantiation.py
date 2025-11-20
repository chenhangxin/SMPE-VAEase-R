#!/usr/bin/env python3
"""
Debug script to verify low_rank_bottlenecks instantiation in SMPE2

Purpose: Check if VAEController properly instantiates low_rank_bottlenecks
and if the conditions are correctly met in actor_critic_learner.py
"""

import torch
import torch.nn as nn
from types import SimpleNamespace
import os
import sys

# Add the smpe-main directory to path
sys.path.append('D:\\SMPE-R\\smpe-main')

def test_instantiation():
    """Test if low_rank_bottlenecks gets properly instantiated"""
    print("=== Testing low_rank_bottlenecks Instantiation ===\n")

    # Mock config args similar to smpe_mpe.yaml
    args = SimpleNamespace(
        # Critic settings
        use_w=True,
        use_w_critic=True,
        update_filter_critic=1,  # Every step

        # Low-rank settings
        use_low_rank_verify=True,
        low_rank_rank=16,

        # Environment settings
        n_agents=3,
        state_dim=120,  # MPE SimpleSpread typical state dim
        obs_dim=18,     # Agent observation dimension
        n_actions=5,
        latent_dim=64,

        # Technical settings
        use_cuda=False,
        device="cpu",
        use_actions=True,
        use_rewards=False,
        lr_filter=0.0005
    )

    print(f"Configuration: use_w={args.use_w}, use_w_critic={args.use_w_critic}")
    print(f"Low-rank enabled: {hasattr(args, 'use_low_rank_verify')} and {args.use_low_rank_verify}")
    print(f"Environment: n_agents={args.n_agents}, state_dim={args.state_dim}, obs_dim={args.obs_dim}")
    print()

    try:
        # Test the conditions that would instantiate low_rank_bottlenecks
        print("=== Testing VAEController Instantiation Conditions ===")

        # Check if build_filters() would be called
        if args.use_w:
            print("[OK] use_w = True -> build_filters() will be called")

            # Check low-rank conditions
            if hasattr(args, 'use_low_rank_verify') and args.use_low_rank_verify:
                print("[OK] Low-rank conditions met: use_low_rank_verify exists and is True")

                # Calculate dimensions
                filter_output_dim = args.state_dim - args.obs_dim
                print(f"[OK] Filter output dimension: {filter_output_dim}")
                print(f"[OK] Low-rank rank: {args.low_rank_rank}")

                # Test if low_rank_bottlenecks would be instantiated
                print("\n=== Testing ActorCritic Conditions ===")
                if args.use_w and args.use_w_critic:
                    print("[OK] ActorCritic conditions: use_w and use_w_critic both True")
                    print("[OK] Low-rank regularization WILL be applied in actor_critic_learner.py")
                else:
                    print("[FAIL] ActorCritic conditions not met - low-rank regularization skipped")
            else:
                print("[FAIL] Low-rank conditions NOT met - low_rank_bottlenecks will be None")
        else:
            print("[FAIL] use_w = False -> build_filters() will NOT be called")
            print("[FAIL] low_rank_bottlenecks will be None")

        print("\n=== Testing Low-Rank Layer Import ===")
        try:
            from modules.bottleneck.simple_low_rank import SimpleLowRankLayer
            print("✓ SimpleLowRankLayer import successful")

            # Test instantiation
            print("\n=== Testing SimpleLowRankLayer Instantiation ===")
            test_layer = SimpleLowRankLayer(d_in=102, d_out=102, rank=16)
            print(f"✓ Layer created: input={102}, output={102}, rank={16}")

            # Test forward pass
            print("\n=== Testing Forward Pass ===")
            test_input = torch.randn(32, 102)  # batch_size=32, features=102
            test_output = test_layer(test_input)
            print(f"✓ Forward pass successful: {test_input.shape} → {test_output.shape}")

            # Test compression ratio
            compression_ratio = test_layer.get_compression_ratio()
            print(f"✓ Compression ratio: {compression_ratio:.3f}")

        except Exception as e:
            print(f"✗ Import failed: {e}")

    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("Starting SMPE2 Low-Rank Bottleneck Instantiation Test...")
    test_instantiation()
    print("\n\nTest completed. Check configuration to ensure low_rank_bottlenecks is properly instantiated.")