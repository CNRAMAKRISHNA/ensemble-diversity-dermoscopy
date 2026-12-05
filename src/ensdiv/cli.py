import argparse

from ensdiv import config, queue, status


def main() -> None:
    p = argparse.ArgumentParser(prog="ensdiv", description="run pipeline stages in order; every stage resumes from its manifests")
    p.add_argument("stages", nargs="+", choices=["all", "status", *queue.STAGES])
    p.add_argument("--folds", type=int, nargs="+")
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run into outputs_smoke/")
    p.add_argument("--force", action="store_true", help="recompute even when a manifest with the same key exists")
    a = p.parse_args()
    cfg = config.load(smoke=a.smoke, force=a.force)
    if a.stages == ["status"]:
        print(status.report(cfg.out))
        return
    folds = a.folds or (cfg.smoke.folds if a.smoke else list(range(cfg.groups.folds)))
    stages = queue.STAGES if a.stages == ["all"] else [s for s in queue.STAGES if s in a.stages]
    queue.run(cfg, stages, folds)


if __name__ == "__main__":
    main()
