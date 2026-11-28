"""Command line of FuncMap.

    funcmap fields                                        what a screen description contains
    funcmap check    --screen screen.yaml --measured measured.csv
    funcmap predict  --screen screen.yaml --measured measured.csv --out results/
    funcmap example  --screen-id 46 --k 50 --out example/  write a description and measured genes from a corpus screen
    funcmap download                                      fetch weights, database and text encoder
    funcmap add-screen --screen my_screen.yaml --effects my_effects.csv --out my_assets/
                                                          add a screen of your own to a copy of the database
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

from . import __version__, assets as A


@contextlib.contextmanager
def _quiet(verbose: bool):
    """Hide the progress lines of the research modules and library warnings unless --verbose is given."""
    if verbose:
        yield
        return
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore", UserWarning); warnings.simplefilter("ignore", FutureWarning)
        yield


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="funcmap", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"funcmap {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(q, needs_inputs=True):
        q.add_argument("--assets", help="folder with corpus/, features/, weights/, text_encoder/ "
                                        "(default: $FUNCMAP_ASSETS, else ~/.cache/funcmap)")
        q.add_argument("--verbose", action="store_true", help="show the progress lines of the model code and library warnings")
        if needs_inputs:
            q.add_argument("--screen", required=True, help="screen description (YAML or JSON)")
            q.add_argument("--measured", required=True, help="CSV with columns gene,effect (the measured genes)")

    q = sub.add_parser("fields", help="list the fields of a screen description and their allowed values"); common(q, False)
    q = sub.add_parser("check", help="validate the inputs without running the model (no GPU)"); common(q)
    q = sub.add_parser("predict", help="predict every unmeasured gene"); common(q)
    q.add_argument("--out", required=True, help="output folder (predictions.csv, run_report.json)")
    q.add_argument("--candidates", help="file with one gene per line: predict only these genes "
                                        "(default: every gene measured in a prior screen of the same organism)")
    q.add_argument("--device", default="cuda", help="cuda (default) or cpu (very slow)")
    q.add_argument("--weights", help="folder with weights you trained yourself (training/export_weights.py); "
                                     "default: the weights/ folder of the assets")
    q.add_argument("--seed", type=int, default=0, help="seed of the model's ensemble and of any subsampling")
    q.add_argument("--top", type=int, default=50,
                   help="genes called per class: the N best of the enriched ranking and the N best of the depleted "
                        "ranking get a class in the `call` column (default 50)")
    q.add_argument("--max-context", type=int, default=1000,
                   help="largest number of measured genes given to the model (default 1000, the published setting)")
    q = sub.add_parser("example", help="write screen.yaml and measured.csv from a corpus screen"); common(q, False)
    q.add_argument("--screen-id", type=int, required=True); q.add_argument("--k", type=int, default=50)
    q.add_argument("--out", required=True); q.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("download", help="fetch weights, database and text encoder from Hugging Face"); common(q, False)
    q = sub.add_parser("add-screen", help="add a screen of your own to a copy of the database (for training, or as prior data)")
    common(q, False)
    q.add_argument("--screen", required=True, help="screen description (YAML or JSON), as for predict")
    q.add_argument("--effects", required=True, help="CSV with one row per gene of the screen: gene,effect and optionally fdr or hit")
    q.add_argument("--out", required=True, help="new assets folder to write (the original is not changed)")
    q.add_argument("--copy", action="store_true", help="copy the unchanged files instead of linking them")
    return p


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    assets = A.resolve(a.assets)
    try:
        if a.command == "download":
            A.download(assets)
            print(f"assets ready in {assets}")
            return 0
        if a.command == "fields":
            A.require(assets, ["features"])
            from .spec import describe_fields
            print(describe_fields(json.loads((assets / "features/levels.json").read_text())))
            return 0
        if a.command == "example":
            A.require(assets, ["corpus", "features"])
            from .example import write_example
            with _quiet(a.verbose):
                written = write_example(assets, a.screen_id, a.k, a.out, a.seed)
            print(json.dumps(written, indent=2))
            return 0
        if a.command == "add-screen":
            A.require(assets, ["corpus", "features", "text_encoder"])
            from .extend import ExtendError, add_screen
            from .spec import SpecError
            try:
                with _quiet(a.verbose):
                    report = add_screen(assets, a.screen, a.effects, a.out, copy=a.copy)
            except (SpecError, ExtendError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            print(json.dumps(report, indent=2, default=str))
            for w in report["notes"]:
                print(f"note: {w}", file=sys.stderr)
            print(f"screen {report['screen_id']} added: {report['genes_added']:,} genes, {report['hits']} hits "
                  f"({report['enriched_hits']} enriched, {report['depleted_hits']} depleted); "
                  f"the database in {a.out} now has {report['screens_in_database']} screens", file=sys.stderr)
            return 0
        from .predict import InputError, run
        from .spec import SpecError
        try:
            if a.command == "check":
                A.require(assets, ["corpus", "features"])
                with _quiet(a.verbose):
                    summary = run(a.screen, a.measured, None, assets, check_only=True)
                print(json.dumps(summary, indent=2))
                print("inputs are valid", file=sys.stderr)
                return 0
            if a.weights:
                A.require(assets, ["corpus", "features", "text_encoder"])
                A.require_weights(a.weights)
            else:
                A.require(assets)
            with _quiet(a.verbose):
                report = run(a.screen, a.measured, a.out, assets, candidates_file=a.candidates, device=a.device,
                             seed=a.seed, max_context=a.max_context, top=a.top, weights_dir=a.weights)
        except (SpecError, InputError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for w in report["warnings"]:
            print(f"note: {w}", file=sys.stderr)
        both = report["calls"]["on_both_lists"]
        if both:
            print(f"note: {len(both)} gene(s) were among the top genes of both rankings and were called by their "
                  f"predicted direction: {', '.join(both[:10])}{' ...' if len(both) > 10 else ''}", file=sys.stderr)
        print(f"{report['predicted_genes']:,} genes predicted from {report['measured_genes']['used_as_context']:,} measured "
              f"genes and {report['prior_screens']['used']} prior screens -> {Path(a.out) / 'predictions.csv'}")
        return 0
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
