"""Compose the stage's Hydra config without leaking CLI paths into Isaac Kit."""

import os
import hydra
from gear_sonic.train_agent_trl import main

if __name__ == "__main__":
    hydra.main(config_path=os.environ["PM01_STAGE_DIR"], config_name="train", version_base="1.1")(
        main.__wrapped__
    )()
