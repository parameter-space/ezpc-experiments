"""Invoke the original extraction and scoring functions with one local runtime."""
import sys


def main(stage, cub, assets, cache, output, device, workers, threads):
    runtime = dict(python=sys.executable, cub_root=cub, assets_dir=assets, cache_dir=cache,
                   output_dir=output, device=device, batch_size=64, workers=int(workers),
                   threads=int(threads), allow_download=False)
    if stage == "extract":
        from ezpc_eval.assets import prepare
        from ezpc_eval.features import extract
        prepare(runtime)
        print(extract(runtime))
    elif stage == "evaluate":
        from ezpc_eval.evaluate import run
        print(run(runtime))
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main(*sys.argv[1:])
