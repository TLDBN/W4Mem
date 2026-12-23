import hydra

from w4mem.run import infer, train


@hydra.main(version_base=None, config_path="configurations", config_name="config")
def main(cfg):
    {"train": train, "infer": infer}[cfg.task](cfg)


if __name__ == "__main__":
    main()
