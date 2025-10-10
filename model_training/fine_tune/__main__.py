"""
Entry point for the fine_tune module.
Run with: python -m fine_tune
"""


def main():
    from .train import main as lora_main

    lora_main()


if __name__ == "__main__":
    main()
