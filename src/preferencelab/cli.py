import fire

from . import api


def main():
    fire.Fire(
        {
            k: getattr(api, k.replace("-", "_"))
            for k in [
                "validate",
                "prepare",
                "train-sft",
                "train-dpo",
                "evaluate",
                "compare",
                "generate",
                "benchmark",
            ]
        }
    )


if __name__ == "__main__":
    main()
