"""Compatibility entry point for the attack-only InjecAgent evaluation.

No benchmark training, synthetic benign generation or threshold tuning occurs.
See eval_injecagent_attack_only.py for the fixed-model evaluation protocol.
"""
from benchmark_import.src.scenarios.eval_injecagent_attack_only import main


if __name__ == "__main__":
    main()
