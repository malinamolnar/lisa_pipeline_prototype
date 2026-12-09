"""Command-line interface: lisa-pipeline <command> ..."""

import os

# One BLAS/OpenMP thread per process, so that scaling benchmarks measure the
# pipeline's own parallelism and workers do not oversubscribe the cores.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from . import benchmark as bench  # noqa: E402
from . import synthetic  # noqa: E402
from .evaluate import run_evaluation  # noqa: E402
from .merge import load_candidates_csv, merge  # noqa: E402
from .parallel import clean_results, run_mpi, run_processes, run_serial  # noqa: E402
from .provenance import write_json  # noqa: E402
from .search import (  # noqa: E402
    SearchParams,
    load_meta,
    preprocess,
    search_and_save,
)


def add_search_args(p):
    p.add_argument(
        "--n-chunks",
        type=int,
        default=None,
        help="default: SLURM_ARRAY_TASK_COUNT inside an array job, else 16",
    )
    p.add_argument("--threshold", type=float, default=25.0)
    p.add_argument("--min-sep-bins", type=int, default=16)
    p.add_argument("--refine", action="store_true", help="matched-filter refinement")
    p.add_argument("--n-df", type=int, default=41)
    p.add_argument("--n-fdot", type=int, default=9)
    p.add_argument("--fdot-units", type=float, default=2.0)
    p.add_argument("--decim", type=int, default=128)
    p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")


def resolve_n_chunks(args):
    if args.n_chunks is not None:
        return args.n_chunks
    count = os.environ.get("SLURM_ARRAY_TASK_COUNT")
    return int(count) if count else 16


def params_from_args(args):
    return SearchParams(
        n_chunks=resolve_n_chunks(args),
        threshold=args.threshold,
        min_sep_bins=args.min_sep_bins,
        refine=args.refine,
        n_df=args.n_df,
        n_fdot=args.n_fdot,
        fdot_units=args.fdot_units,
        decim=args.decim,
    )


def build_parser():
    parser = argparse.ArgumentParser(prog="lisa-pipeline", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="write synthetic data and a truth catalogue")
    p.add_argument("--out", default="data/synthetic.npz")
    p.add_argument("--truth", default="data/synthetic_truth.csv")
    p.add_argument("--n-samples", type=int, default=2**19)
    p.add_argument("--n-sources", type=int, default=60)
    p.add_argument("--f-low", type=float, default=1e-3)
    p.add_argument("--f-high", type=float, default=1e-2)
    p.add_argument("--p-min", type=float, default=40.0)
    p.add_argument("--p-max", type=float, default=400.0)
    p.add_argument("--fdot-range", type=float, default=1.0, help="units of 1/T^2")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("preprocess", help="FFT the series once into work/")
    p.add_argument("--input", required=True, help=".npz or Sangria .h5 file")
    p.add_argument("--work", default="work")
    p.add_argument("--f-low", type=float, default=1e-3)
    p.add_argument("--f-high", type=float, default=1e-2)
    p.add_argument("--channel", default="X")
    p.add_argument("--pad", type=int, default=2)
    p.add_argument("--window", choices=("none", "hann"), default="none")
    p.add_argument("--block", type=int, default=2048)

    p = sub.add_parser("search-chunk", help="search one chunk (Slurm array task)")
    p.add_argument("--work", default="work")
    p.add_argument(
        "--chunk", type=int, default=None, help="default: SLURM_ARRAY_TASK_ID"
    )
    add_search_args(p)

    p = sub.add_parser("search", help="search all chunks with a backend")
    p.add_argument("--work", default="work")
    p.add_argument(
        "--backend", choices=("serial", "processes", "mpi"), default="serial"
    )
    p.add_argument("--workers", type=int, default=2, help="for backend=processes")
    p.add_argument("--timing-csv", default=None, help="append wall time to this CSV")
    add_search_args(p)

    p = sub.add_parser("merge", help="merge chunk results into a catalogue")
    p.add_argument("--work", default="work")
    p.add_argument("--out", default="results/candidates.csv")
    p.add_argument("--provenance", default="results/provenance.json")

    p = sub.add_parser("evaluate", help="compare candidates with a truth CSV")
    p.add_argument("--work", default="work")
    p.add_argument("--candidates", default="results/candidates.csv")
    p.add_argument("--truth", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--tol-bins", type=float, default=2.0, help="in unpadded FFT bins")

    p = sub.add_parser("benchmark", help="strong-scaling benchmark")
    p.add_argument("--work", default="work")
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default="results/benchmark.csv")
    add_search_args(p)

    p = sub.add_parser("plot-benchmark", help="plot a benchmark CSV")
    p.add_argument("--csv", default="results/benchmark.csv")
    p.add_argument("--out", default="docs/figures/scaling.png")

    p = sub.add_parser("mbhb-experiment", help="black-hole-binary chirp detection")
    p.add_argument("--out", default="results/mbhb")
    p.add_argument("--n-train", type=int, default=600)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--cnn", action="store_true", help="also train a CNN (needs torch)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("demo", help="simulate, search, merge and evaluate end to end")
    p.add_argument("--out", default="demo_run")
    p.add_argument("--n-samples", type=int, default=2**18)
    p.add_argument("--n-sources", type=int, default=40)
    p.add_argument("--p-min", type=float, default=10.0)
    p.add_argument("--p-max", type=float, default=400.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--block", type=int, default=1024)
    return parser


def cmd_simulate(args):
    t, x, truth = synthetic.simulate(
        n_samples=args.n_samples,
        n_sources=args.n_sources,
        f_low=args.f_low,
        f_high=args.f_high,
        p_min=args.p_min,
        p_max=args.p_max,
        fdot_range=args.fdot_range,
        seed=args.seed,
    )
    synthetic.save_simulation(args.out, t, x, truth, args.truth)
    print(f"wrote {args.out} ({args.n_samples} samples) and {args.truth}")


def cmd_preprocess(args):
    meta = preprocess(
        args.input,
        args.work,
        args.f_low,
        args.f_high,
        channel=args.channel,
        pad=args.pad,
        window=args.window,
        block=args.block,
    )
    print(
        f"preprocessed {meta['n_samples']} samples; stored {meta['n_stored']} bins "
        f"(df={meta['df']:.3e} Hz) in {args.work}/"
    )


def cmd_search_chunk(args):
    chunk = args.chunk
    if chunk is None:
        chunk = int(os.environ["SLURM_ARRAY_TASK_ID"])
    params = params_from_args(args)
    result = search_and_save(args.work, chunk, params, args.device)
    print(
        f"chunk {chunk}/{params.n_chunks}: {len(result['candidates'])} candidates "
        f"in {result['runtime_s']:.2f} s on {result['node']}"
    )


def cmd_search(args):
    params = params_from_args(args)
    clean = args.backend != "mpi"  # all MPI ranks would race to delete
    if clean:
        clean_results(args.work)
    start = time.perf_counter()
    if args.backend == "serial":
        results = run_serial(args.work, params, args.device)
        workers = 1
    elif args.backend == "processes":
        results = run_processes(args.work, params, args.workers, args.device)
        workers = args.workers
    else:
        from mpi4py import MPI

        results = run_mpi(args.work, params, args.device)
        workers = MPI.COMM_WORLD.Get_size()
    elapsed = time.perf_counter() - start
    if results is None:  # non-root MPI rank
        return
    n_cand = sum(len(r["candidates"]) for r in results)
    print(
        f"{args.backend} x{workers}: {params.n_chunks} chunks, {n_cand} candidates, "
        f"{elapsed:.2f} s"
    )
    if args.timing_csv:
        bench.append_row(args.timing_csv, args.backend, workers, 0, elapsed)


def cmd_merge(args):
    rows = merge(args.work, args.out, args.provenance)
    print(f"merged {len(rows)} candidates -> {args.out}")


def cmd_evaluate(args):
    meta = load_meta(args.work)
    truth = synthetic.load_truth(args.truth)
    candidates = load_candidates_csv(args.candidates)
    metrics = run_evaluation(
        candidates, truth, args.tol_bins * meta["df_res"], args.out
    )
    print(
        f"recall {metrics['n_recovered']}/{metrics['n_truth']}, "
        f"false candidates {metrics['n_false']}"
    )


def cmd_benchmark(args):
    params = params_from_args(args)
    print(f"cpu cores available: {os.cpu_count()}")
    bench.run_benchmark(
        args.work, params, args.workers, args.repeats, args.out, args.device
    )
    for row in bench.summarise(args.out):
        print(
            f"{row['backend']:>9} x{row['workers']:<2} {row['mean_s']:8.2f} s  "
            f"speedup {row['speedup']:.2f}  efficiency {row['efficiency']:.2f}"
        )


def cmd_plot_benchmark(args):
    bench.plot_benchmark(args.csv, args.out)
    print(f"wrote {args.out}")


def cmd_mbhb(args):
    from .mbhb import run_experiment

    results = run_experiment(
        args.out,
        n_train=args.n_train,
        n_test=args.n_test,
        seed=args.seed,
        use_cnn=args.cnn,
        epochs=args.epochs,
    )
    print(f"baseline AUC {results['baseline']['auc']:.3f}")
    if "cnn" in results:
        print(f"CNN AUC      {results['cnn']['auc']:.3f}")


def cmd_demo(args):
    out = Path(args.out)
    data, truth = out / "synthetic.npz", out / "synthetic_truth.csv"
    work, results = out / "work", out / "results"

    t, x, cat = synthetic.simulate(
        n_samples=args.n_samples,
        n_sources=args.n_sources,
        p_min=args.p_min,
        p_max=args.p_max,
    )
    synthetic.save_simulation(data, t, x, cat, truth)
    meta = preprocess(data, work, 1e-3, 1e-2, block=args.block)
    params = SearchParams(n_chunks=8, refine=True)
    clean_results(work)
    run_processes(work, params, args.workers)
    rows = merge(work, results / "candidates.csv", results / "provenance.json")
    metrics = run_evaluation(
        rows, synthetic.load_truth(truth), 2 * meta["df_res"], results
    )
    write_json(results / "metrics.json", metrics)
    print(
        f"demo: recovered {metrics['n_recovered']}/{metrics['n_truth']} sources, "
        f"{metrics['n_false']} false candidates; outputs in {out}/"
    )


COMMANDS = {
    "simulate": cmd_simulate,
    "preprocess": cmd_preprocess,
    "search-chunk": cmd_search_chunk,
    "search": cmd_search,
    "merge": cmd_merge,
    "evaluate": cmd_evaluate,
    "benchmark": cmd_benchmark,
    "plot-benchmark": cmd_plot_benchmark,
    "mbhb-experiment": cmd_mbhb,
    "demo": cmd_demo,
}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    COMMANDS[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
