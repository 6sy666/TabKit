"""Train this external family through the shared pretraining entry point."""

import sys

from examples.pretrain import main
from examples.similarity import register

if __name__ == "__main__":
    register(cell_dim=8)
    main(["--model", "Similarity", *sys.argv[1:]])
