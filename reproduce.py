import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")


def run():
    from cordon.paper.cli import main

    return main()


if __name__ == "__main__":
    raise SystemExit(run())
