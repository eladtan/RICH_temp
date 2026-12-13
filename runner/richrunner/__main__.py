"""rich-runner: the command line. `rich-runner --help` lists the commands; every command takes --json for
machine-readable output (for scripts and AI agents)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List

from .context import Context
from .features import scan
from .plan import build_flags_known, make_plan
from .runs import list_tests, load_test
from .spec import JobSpec
from .submit import cancel, job_file, list_jobs, submit

EXAMPLES = """\
examples:
  rich-runner gui                                  # the web GUI (prints the link)
  rich-runner tests                                # what runs/ has
  rich-runner features --test RMTV                 # the VOLT feature hierarchy found in the code
  rich-runner partitions                           # SLURM partitions and their nodes
  rich-runner modules --search mpi                 # your Lmod collections, and modules to add
  rich-runner check --test RMTV --nodes 2 --cpus-per-task 8 --feature default=openmp:8 \\
                    --feature rich.hydro=serial --arg n=48 --arg octant=true --env RICH_OUTPUT_DIR=/data/out
  rich-runner check job.json --set slurm.time=04:00:00 --script run
  rich-runner submit job.json --yes                # --yes accepts the warnings ("are you sure?")
  rich-runner submit job.json --dry-run            # sbatch --test-only; nothing is submitted
  rich-runner init --test RMTV > job.json          # a spec to edit

feature values: serial | openmp[:THREADS] | gpu[:GPUS_PER_RANK] | threads:N | inherit
  A feature without a setting inherits its parent's: rich.hydro <- rich <- default.
exit codes: 0 ok, 1 errors (or a failed submission), 3 warnings not accepted (add --yes)
"""


def _print_json(data) -> None:
    json.dump(data, sys.stdout, indent=2, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o))
    sys.stdout.write("\n")


def _add_spec_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("spec", nargs="?", help="a job spec (JSON); options below override it")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="set any spec field: slurm.nodes=2, build.mode=executable, env.X=1, modules+=hdf5, ...")
    group = parser.add_argument_group("shortcuts")
    group.add_argument("--test")
    group.add_argument("--args", help="more program arguments, as typed (quote them)")
    group.add_argument("--name", help="SLURM job name")
    group.add_argument("--executable", help="run this binary instead of compiling the test")
    group.add_argument("--build-config", help="build_rich.sh configuration")
    group.add_argument("--build-flag", action="append", default=[], help="a build_rich.sh flag (repeat)")
    group.add_argument("--partition")
    group.add_argument("--nodes", type=int)
    group.add_argument("--ntasks", type=int, help="MPI ranks in all")
    group.add_argument("--ntasks-per-node", type=int)
    group.add_argument("--cpus-per-task", type=int, help="cores per rank")
    group.add_argument("--gpus-per-task", type=int)
    group.add_argument("--mem-per-rank", help="e.g. 4 (GB), 4G or 1500M")
    group.add_argument("--time", help="the run's limit, e.g. 02:00:00 or 1-00:00:00 (default: the partition's)")
    group.add_argument("--build-time", help="the build job's limit (default 00:10:00)")
    group.add_argument("--account", help="see `partitions`")
    group.add_argument("--qos", help="see `partitions`")
    group.add_argument("--nodelist", help="nodes the job must have, e.g. gpul40sg[1-2]")
    group.add_argument("--exclude", help="nodes the job must not have, e.g. d26g[1-4]")
    group.add_argument("--constraint", help="node features, e.g. d26g (only d26g* nodes) or 'd26g|l20g'; see "
                       "`partitions`")
    group.add_argument("--mail", nargs="?", const="END,FAIL", metavar="TYPES",
                       help="mail when the job ends or fails (or the given types: BEGIN,END,FAIL,TIME_LIMIT_80,ALL)")
    group.add_argument("--mail-user", help="the address (default: your user name on the cluster)")
    group.add_argument("--exclusive", dest="exclusive", action="store_const", const=True, default=None,
                       help="whole nodes (the default)")
    group.add_argument("--no-exclusive", dest="exclusive", action="store_const", const=False,
                       help="let other jobs use the nodes' idle cores")
    group.add_argument("--collection", help="Lmod collection to restore ('none' for none; see `modules`)")
    group.add_argument("--launcher", help="mpirun, srun, or a path")
    group.add_argument("--module", action="append", default=[], help="an Lmod module to load after the collection, "
                       "e.g. an MPI (repeat)")
    group.add_argument("--feature", action="append", default=[], metavar="NAME=VALUE",
                       help="where a feature runs: default=openmp:8, rich.hydro=gpu, storm=serial (repeat)")
    group.add_argument("--env", action="append", default=[], metavar="NAME=VALUE", help="job environment (repeat)")
    group.add_argument("--arg", action="append", default=[], metavar="NAME=VALUE",
                       help="a test argument (see `test NAME`): n=48, octant=true, Nx=128 (repeat)")


def spec_from_arguments(args: argparse.Namespace) -> JobSpec:
    spec = JobSpec.load(Path(args.spec)) if args.spec else JobSpec()
    overrides: List[str] = []
    simple = {"test": "test", "args": "args", "name": "name", "build_config": "build.config",
              "partition": "slurm.partition", "nodes": "slurm.nodes", "ntasks": "slurm.ntasks",
              "ntasks_per_node": "slurm.ntasks_per_node", "cpus_per_task": "slurm.cpus_per_task",
              "gpus_per_task": "slurm.gpus_per_task", "mem_per_rank": "slurm.mem_per_rank", "time": "slurm.time",
              "account": "slurm.account", "qos": "slurm.qos", "nodelist": "slurm.nodelist",
              "exclude": "slurm.exclude", "constraint": "slurm.constraint", "build_time": "build.time",
              "collection": "module_collection", "launcher": "mpi.launcher", "mail_user": "mail.user"}
    for attribute, key in simple.items():
        value = getattr(args, attribute)
        if value is not None:
            overrides.append(f"{key}={value}")
    if args.exclusive is not None:
        overrides.append(f"slurm.exclusive={'true' if args.exclusive else 'false'}")
    if args.mail is not None or args.mail_user:
        overrides.append("mail.enabled=true")
    if args.mail:
        overrides += ["mail.types="] + [f"mail.types+={m}" for m in args.mail.split(",") if m.strip()]
    if args.executable:
        overrides += ["build.mode=executable", f"build.executable={args.executable}"]
    overrides += [f"build.flags+={flag}" for flag in args.build_flag]
    overrides += [f"modules+={module}" for module in args.module]
    overrides += [f"feature.{item}" for item in args.feature]
    overrides += [f"env.{item}" for item in args.env]
    overrides += [f"arg.{item}" for item in args.arg]
    spec.apply_overrides(overrides + args.set)
    return spec


def _print_issues(plan) -> None:
    marks = {"error": "ERROR  ", "warning": "WARNING", "note": "note   "}
    for issue in plan.issues:
        where = f" [{issue.field}]" if issue.field else ""
        print(f"  {marks[issue.level]} {issue.message}{where}")


def _print_plan(plan) -> None:
    layout = plan.layout
    print(f"job {plan.job_name}: {plan.spec['test'] or plan.source_binary} {plan.program_args}".rstrip())
    if layout:
        node = layout.node
        node_text = (f"{node['cores']} cores in {node['sockets']} sockets, "
                     f"{node['memory_mb'] // 1024 if node['memory_mb'] else '?'} GB, {node['gpus']} GPUs") if node else "?"
        print(f"  {layout.nodes} node(s) of {plan.spec['slurm']['partition'] or '?'} ({node_text})")
        print(f"  {layout.ntasks} ranks, {layout.ranks_per_node} per node, {layout.cpus_per_task} cores each"
              + (f", {layout.gpus_per_task} GPU(s) each" if layout.gpus_per_task else ""))
        if layout.rank_sockets:
            print("  ranks on a node: " + "  ".join(
                f"r{rank}:cores {cores[0]}-{cores[-1]}/socket {'+'.join(map(str, sockets))}"
                for rank, (cores, sockets) in enumerate(zip(layout.rank_cores, layout.rank_sockets))))
    print("  features:")
    for item in plan.features:
        r = item["resolved"]
        own = item["setting"]
        how = r["backend"] + (f" x{r['threads']}" if r["backend"] == "openmp" else "") + \
            (f" {r['gpus']} GPU" if r["backend"] == "gpu" else "")
        source = "set here" if own else f"from {r['origin'].get('backend', '?')}"
        kind = "" if item["is_feature"] or item["name"] == "default" else " (group)"
        print(f"    {'  ' * item['depth']}{item['name']}{kind}: {how}  [{source}]")
    if plan.build_command:
        print(f"  build: {plan.build_command}")
    print(f"  modules: collection {plan.spec['module_collection']}" +
          (f" + {' '.join(plan.spec['modules'])}" if plan.spec['modules'] else "") +
          f"; MPI {plan.mpi_module or '(none)'} via {plan.spec['mpi']['launcher']}")
    print(f"  run in: {plan.workdir}")
    print(f"  OMP_NUM_THREADS={plan.omp_threads}")
    if plan.issues:
        print("checks:")
        _print_issues(plan)
    print("OK" if plan.ok and not plan.warnings else
          ("OK with warnings (submit needs --yes)" if plan.ok else "NOT OK: fix the errors"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rich-runner", description="Configure, check and submit RICH runs.",
                                     epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", help="site settings to use (default: by SLURM's ClusterName)")
    parser.add_argument("--jobs-dir", help="where job directories go (default runner/jobs)")
    commands = parser.add_subparsers(dest="command")

    gui = commands.add_parser("gui", help="serve the web GUI")
    gui.add_argument("--port", type=int, default=8766)
    gui.add_argument("--host", default="127.0.0.1")
    gui.add_argument("--no-token", action="store_true", help="no access token (only on a private machine)")

    modules = commands.add_parser("modules", help="your Lmod collections and the modules Lmod has")
    modules.add_argument("--collection", help="list what this collection loads")
    modules.add_argument("--search", help="only modules containing this text")
    modules.add_argument("--json", action="store_true")
    for name, help_text in (("tests", "tests under runs/"), ("partitions", "SLURM partitions and nodes"),
                            ("jobs", "jobs submitted with the runner"),
                            ("build-flags", "flags build_rich.sh takes")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--json", action="store_true")
    test = commands.add_parser("test", help="a test's options and environment variables")
    test.add_argument("name")
    test.add_argument("--json", action="store_true")
    features = commands.add_parser("features", help="the VOLT feature hierarchy in the code")
    features.add_argument("--test", help="include runs/<test>'s own loops")
    features.add_argument("--locations", action="store_true", help="list where each feature's loops are")
    features.add_argument("--json", action="store_true")
    init = commands.add_parser("init", help="print a job spec to start from")
    _add_spec_arguments(init)
    check = commands.add_parser("check", help="check a job: errors, warnings, layout, features, scripts")
    _add_spec_arguments(check)
    check.add_argument("--json", action="store_true")
    check.add_argument("--script", choices=["run", "build", "volt", "all"], help="print a generated file")
    sub = commands.add_parser("submit", help="check and submit a job")
    _add_spec_arguments(sub)
    sub.add_argument("--yes", action="store_true", help="accept the warnings")
    sub.add_argument("--dry-run", action="store_true", help="ask SLURM (sbatch --test-only); submit nothing")
    sub.add_argument("--json", action="store_true")
    output = commands.add_parser("output", help="print a file of a job directory (default: the run's output)")
    output.add_argument("job", help="job directory name (see `jobs`)")
    output.add_argument("file", nargs="?")
    cancel_parser = commands.add_parser("cancel", help="scancel a job's SLURM jobs")
    cancel_parser.add_argument("job")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    context = Context(site=args.site, jobs_dir=Path(args.jobs_dir) if args.jobs_dir else None)

    try:
        if args.command == "gui":
            from .server import serve
            serve(context, args.host, args.port, token=not args.no_token)
            return 0
        if args.command == "tests":
            names = list_tests(context.runs_dir)
            _print_json(names) if args.json else print("\n".join(names))
            return 0
        if args.command == "test":
            found = load_test(context.runs_dir, args.name, context.repo_root)
            if found is None:
                print(f"no test runs/{args.name}", file=sys.stderr)
                return 1
            if args.json:
                _print_json(found.to_dict())
            else:
                print(f"{found.name}: {found.description}")
                for variable in found.environment:
                    print(f"  env {variable.name} ({'required' if variable.required else 'default ' + variable.default})"
                          f"  {variable.help}")
                for option in found.options:
                    name = option.name if option.kind == "positional" else "--" + option.name
                    kind = "flag" if option.kind == "flag" else f"<{option.type}>"
                    default = f" = {option.default_value or option.default}" if (option.default_value or
                                                                                  option.default) else ""
                    choices = f" [{'|'.join(option.choices)}]" if option.choices else ""
                    where = " (positional)" if option.kind == "positional" else ""
                    print(f"  {name} {kind}{default}{choices}{where}  {option.help}")
            return 0
        if args.command == "features":
            result = scan(context.repo_root, context.runs_dir / args.test if args.test else None)
            if args.json:
                _print_json(result.to_dict())
                return 0
            for node in result.tree():
                kind = "" if node["is_feature"] or node["name"] == "default" else "  (group)"
                count = f"  {node['uses']} loop(s)" if node["uses"] else ""
                print(f"{'  ' * node['depth']}{node['name']}{kind}{count}")
                if args.locations:
                    for location in result.features.get(node["name"], None).uses if node["is_feature"] else []:
                        print(f"{'  ' * (node['depth'] + 2)}{location.file}:{location.line} ({location.kind})")
            for use in result.dynamic:
                print(f"  (feature from a variable: {use.file}:{use.line} {use.expression})")
            return 0
        if args.command == "partitions":
            partitions = context.slurm.partitions()
            if args.json:
                _print_json([{**p.to_dict(), "access": context.slurm.partition_access(p.name)} for p in partitions])
                return 0
            for p in partitions:
                print(f"{p.name}{' (default)' if p.default else ''}: {p.total_nodes} nodes, max time {p.max_time}, "
                      f"{p.state}")
                for t in p.node_types:
                    print(f"    {t.count} x {t.cores} cores ({t.sockets} sockets x {t.cores_per_socket}), "
                          f"{t.memory_mb // 1024 if t.memory_mb else '?'} GB"
                          + (f", {t.gpus} GPU {t.gpu_type}" if t.gpus else ""))
                if p.features:
                    print("    features (--constraint): " + ", ".join(f"{f} ({n})" for f, n in p.features.items()))
                access = context.slurm.partition_access(p.name)
                for account in access["accounts"]:
                    qos = access["qos"].get(account, [])
                    default = access["default_qos"].get(account, "")
                    limits = access["qos_limits"].get(default, {})
                    text = ", ".join(f"{k}={v}" for k, v in {**limits.get("max_tres_per_user", {}),
                                                              **limits.get("group_tres", {})}.items())
                    print(f"    account {account}{' (default)' if account == access['default_account'] else ''}: "
                          f"QOS {', '.join(qos) or '-'}" + (f" (default {default}" + (f"; limits {text}" if text
                                                                                       else "") + ")" if default else ""))
            return 0
        if args.command == "modules":
            if args.collection:
                loaded = context.slurm.collection_modules(args.collection)
                _print_json(loaded) if args.json else print("\n".join(loaded))
                return 0
            available = [m for m in context.slurm.available_modules()
                         if not args.search or args.search.lower() in m.lower()]
            data = {"default_collection": context.site.default_collection,
                    "collections": context.slurm.collections(), "modules": available}
            if args.json:
                _print_json(data)
            else:
                print(f"collections (default {data['default_collection'] or 'none'}): {' '.join(data['collections'])}")
                print("modules:\n  " + "\n  ".join(available))
            return 0
        if args.command == "build-flags":
            flags = build_flags_known(context.repo_root)
            _print_json(flags) if args.json else print("\n".join(flags))
            return 0
        if args.command == "init":
            spec = spec_from_arguments(args)
            _print_json(spec.to_dict())
            return 0
        if args.command == "check":
            plan = make_plan(context, spec_from_arguments(args))
            if args.json:
                _print_json(plan.to_dict())
            elif args.script:
                files = {"run": plan.run_script, "build": plan.build_script, "volt": plan.volt_config}
                for key in (files if args.script == "all" else [args.script]):
                    if args.script == "all":
                        print(f"==== {key}")
                    print(files[key] or f"(no {key} script)", end="")
            else:
                _print_plan(plan)
            return 0 if plan.ok else 1
        if args.command == "submit":
            result = submit(context, spec_from_arguments(args), confirm_warnings=args.yes, dry_run=args.dry_run)
            if args.json:
                _print_json(result.to_dict())
            else:
                for message in result.messages:
                    print(message)
                if result.needs_confirmation:
                    print("Are you sure? Re-run with --yes to submit anyway.")
                elif result.ok:
                    ids = ", ".join(f"{k} {v}" for k, v in result.job_ids.items())
                    print(f"submitted: {ids}\njob directory: {result.job_dir}" if not args.dry_run
                          else "SLURM would accept the job (nothing submitted).")
            if result.ok:
                return 0
            return 3 if result.needs_confirmation else 1
        if args.command == "jobs":
            jobs = list_jobs(context)
            if args.json:
                _print_json(jobs)
            else:
                for job in jobs:
                    states = ", ".join(f"{k} {job['job_ids'][k]}: {v or '?'}" for k, v in job["states"].items())
                    print(f"{job['id']}  {states}")
            return 0
        if args.command == "output":
            name = args.file
            if not name:
                outputs = sorted((Path(context.jobs_dir) / args.job).glob("*.out"), key=lambda p: p.stat().st_mtime)
                if not outputs:
                    print("no output yet", file=sys.stderr)
                    return 1
                name = outputs[-1].name
            print(job_file(context, args.job, name), end="")
            return 0
        if args.command == "cancel":
            print(cancel(context, args.job))
            return 0
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(f"rich-runner: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
