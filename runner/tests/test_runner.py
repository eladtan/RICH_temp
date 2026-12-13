"""Unit tests of the runner (no SLURM needed: the cluster is a stub).

    python3 -m unittest discover -s runner/tests
"""

import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from richrunner import features as feat  # noqa: E402
from richrunner.cluster import Node, NodeType, Partition  # noqa: E402
from richrunner.context import Context  # noqa: E402
from richrunner.plan import make_plan  # noqa: E402
from richrunner.spec import JobSpec  # noqa: E402


def two_socket_partition(name="core", gpus=0, cores_per_socket=8, max_time=0):
    node = NodeType(cores=2 * cores_per_socket, sockets=2, cores_per_socket=cores_per_socket, threads_per_core=1,
                    memory_mb=64000, gpus=gpus, gpu_type="l40s" if gpus else "", count=4,
                    names=[f"n{i}" for i in range(4)])
    return Partition(name, True, "UP", "1-00:00:00", max_time, 0, 4, [node], features={"d26g": 2, "l20g": 2})


class StubCluster:
    def __init__(self, partitions):
        self._partitions = partitions

    def partitions(self):
        return self._partitions

    def partition(self, name):
        if not name:
            return next((p for p in self._partitions if p.default), None)
        return next((p for p in self._partitions if p.name == name), None)

    def available_modules(self):
        return ["openmpi/4.1.6/gcc/12.3.0", "openmpi/5.0.1/gcc/12.2.0", "gcc/12.3.0", "gcc/14.2.0", "gcc/15.1.0",
                "gcc/12.2.0", "boost/1.78.0", "cuda/12.9.1"]

    def has_module(self, name):
        return any(m == name or m.startswith(name + "/") for m in self.available_modules())

    def collections(self):
        return ["default", "rich_gcc12", "old"]

    def collection_modules(self, name):
        return {"default": ["boost/1.78.0", "openmpi/4.1.6/gcc/12.3.0", "gcc/15.1.0"],
                "rich_gcc12": ["gcc/12.2.0"], "old": ["slurm/21.08.6", "gcc/12.2.0"]}.get(name, [])

    def module_prefix(self, module):
        return "/software/" + module

    def hostnames(self, expression):
        return expression.split(",")

    node_features = {"n0": ["d26g"], "n1": ["d26g"], "n2": ["l20g"], "n3": ["l20g"]}

    def nodes(self):
        return [Node(name, "idle", [p.name], self.node_features.get(name, []), kind.cores, kind.gpus, kind.gpu_type,
                     kind.memory_mb) for p in self._partitions for kind in p.node_types for name in kind.names]

    def partition_access(self, partition):
        return self.access

    access = {"accounts": ["phys_users"], "default_account": "phys_users", "qos": {"phys_users": ["maorm"]},
              "default_qos": {"phys_users": "maorm"},
              "qos_limits": {"maorm": {"max_wall": "", "max_tres_per_user": {}, "group_tres": {"cpu": 1024,
                                                                                               "gres/gpu": 2}}}}


def context_with(partitions):
    context = Context(site="phys")
    context.slurm = StubCluster(partitions)
    return context


class CommentsAndScan(unittest.TestCase):
    def test_strip_comments_keeps_lines_and_strings(self):
        text = 'a // "x"\n/* b\n c */ s = "// not a comment";\n'
        stripped = feat.strip_comments(text)
        self.assertEqual(stripped.count("\n"), text.count("\n"))
        self.assertNotIn('"x"', stripped)
        self.assertIn('"// not a comment"', stripped)

    def test_scan_finds_features_hierarchy_and_variables(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "source" / "examples").mkdir(parents=True)
            (root / "source" / "a.cpp").write_text(textwrap.dedent('''
                VOLT::Stage stage("hydro.fluxes");
                VOLT::HostParallelFor("hydro/slopes", n, [&](std::size_t i) {});
                // VOLT::Stage commented("hydro.ignored");
                constexpr const char *kFeature = "radiation.transport";
                VOLT::Stage s2(kFeature);
                arrays.feature = "eos";
                VOLT::HostParallelFor(n, [&](std::size_t i) {});
            '''))
            (root / "source" / "examples" / "e.cpp").write_text('VOLT::Stage s("example.only");')
            result = feat.scan(root)
            self.assertEqual(sorted(result.features), ["eos", "hydro.fluxes", "hydro/slopes", "radiation.transport"])
            tree = {node["name"]: node for node in result.tree()}
            self.assertEqual(tree["hydro.fluxes"]["parent"], "hydro")
            self.assertEqual(tree["hydro/slopes"]["parent"], "hydro")
            self.assertFalse(tree["hydro"]["is_feature"])
            self.assertEqual(tree["hydro"]["parent"], "default")
            self.assertNotIn("example.only", tree)


class Inheritance(unittest.TestCase):
    def test_children_inherit_unset_fields(self):
        settings = {"default": feat.Setting("openmp", 4), "rich": feat.Setting("serial"),
                    "rich.gravity": feat.Setting("openmp"), "storm": feat.Setting(threads=2),
                    "storm.transport.gpu": feat.Setting("gpu", gpus=2)}
        names = ["rich.hydro", "rich.gravity", "storm.transport", "storm.transport.gpu", "madvoro.build"]
        r = feat.resolve(names, settings, cores_per_rank=8, gpus_per_rank=1)
        self.assertEqual((r["rich.hydro"].backend, r["rich.hydro"].threads), ("serial", 1))
        self.assertEqual((r["rich.gravity"].backend, r["rich.gravity"].threads), ("openmp", 4))  # threads from default
        self.assertEqual(r["rich.gravity"].origin["backend"], "rich.gravity")
        self.assertEqual(r["rich.gravity"].origin["threads"], "default")
        self.assertEqual((r["storm.transport"].backend, r["storm.transport"].threads), ("openmp", 2))
        self.assertEqual((r["storm.transport.gpu"].backend, r["storm.transport.gpu"].gpus), ("gpu", 2))
        self.assertEqual(r["madvoro.build"].threads, 4)

    def test_top_default_uses_all_cores(self):
        r = feat.resolve(["a.b"], {}, cores_per_rank=8, gpus_per_rank=0)
        self.assertEqual((r["a.b"].backend, r["a.b"].threads), ("openmp", 8))

    def test_volt_config_lists_every_feature(self):
        r = feat.resolve(["rich.hydro"], {"rich": feat.Setting("gpu")}, 8, 1)
        lines = [l.split() for l in feat.volt_config(r).splitlines() if not l.startswith("#")]
        self.assertEqual(lines, [["default", "openmp", "8", "0"], ["rich.hydro", "gpu", "8", "1"]])

    def test_parse(self):
        self.assertEqual(feat.Setting.parse("openmp:8"), feat.Setting("openmp", 8))
        self.assertEqual(feat.Setting.parse("gpu:2"), feat.Setting("gpu", gpus=2))
        self.assertEqual(feat.Setting.parse("threads:3"), feat.Setting(threads=3))
        self.assertTrue(feat.Setting.parse("inherit").is_empty())
        with self.assertRaises(ValueError):
            feat.Setting.parse("cuda")


class Spec(unittest.TestCase):
    def test_overrides_and_round_trip(self):
        spec = JobSpec()
        spec.apply_overrides(["test=RMTV", "slurm.nodes=2", "slurm.exclusive=yes", "env.X=$HOME/y",
                              "modules+=hdf5", "feature.rich.hydro=gpu", "feature.default=openmp:4",
                              "feature.rich.hydro=threads:2"])
        self.assertEqual((spec.slurm.nodes, spec.slurm.exclusive, spec.env["X"], spec.modules),
                         (2, True, "$HOME/y", ["hdf5"]))
        self.assertEqual(spec.features["rich.hydro"], feat.Setting("gpu", 2))
        again = JobSpec.from_dict(spec.to_dict())
        self.assertEqual(again.to_dict(), spec.to_dict())
        with self.assertRaises(ValueError):
            spec.apply_overrides(["slurm.nodez=1"])
        with self.assertRaises(ValueError):
            JobSpec.from_dict({"slurm": {"cores": 3}})


class Planning(unittest.TestCase):
    def plan(self, partitions=None, **overrides):
        """A plan for runs/RMTV; unless told otherwise, the node's cores are shared by one rank per socket."""
        context = context_with(partitions if partitions is not None else [two_socket_partition()])
        spec = JobSpec()
        overrides = {"slurm.cpus_per_task": 0, **overrides}
        spec.apply_overrides(["test=RMTV"] + [f"{k}={v}" for k, v in overrides.items()])
        return make_plan(context, spec)

    def codes(self, plan, level=None):
        return {i.code for i in plan.issues if level is None or i.level == level}

    def test_one_rank_per_socket_is_clean(self):
        plan = self.plan()
        self.assertTrue(plan.ok)
        self.assertEqual(plan.warnings, [])
        self.assertEqual((plan.layout.ranks_per_node, plan.layout.cpus_per_task), (2, 8))
        self.assertIn("--cpus-per-task=8", plan.run_script)
        self.assertIn("export OMP_NUM_THREADS=8", plan.run_script)

    def test_default_is_one_core_per_rank_filling_the_node(self):
        context = context_with([two_socket_partition()])
        spec = JobSpec()
        spec.apply_overrides(["test=RMTV"])
        plan = make_plan(context, spec)
        self.assertTrue(plan.ok, plan.errors)
        self.assertEqual((plan.layout.ranks_per_node, plan.layout.cpus_per_task), (16, 1))
        self.assertEqual(plan.warnings, [])

    def test_rank_straddling_sockets_warns(self):
        plan = self.plan(**{"slurm.cpus_per_task": 6})
        self.assertIn("numa.rank_straddles", self.codes(plan, "warning"))
        self.assertEqual(plan.layout.rank_sockets[1], [0, 1])

    def test_rank_spanning_sockets_warns(self):
        plan = self.plan(**{"slurm.ntasks_per_node": 1})
        self.assertIn("numa.rank_spans_sockets", self.codes(plan, "warning"))

    def test_oversubscription_is_an_error(self):
        plan = self.plan(**{"slurm.cpus_per_task": 12, "slurm.ntasks_per_node": 2})
        self.assertIn("layout.oversubscribed", self.codes(plan, "error"))
        self.assertFalse(plan.ok)

    def test_feature_threads(self):
        plan = self.plan(**{"feature.rich.gravity": "openmp:16", "feature.default": "openmp:4"})
        codes = self.codes(plan)
        self.assertIn("feature.oversubscribed", codes)
        self.assertNotIn("feature.idle_cores", codes)  # rich.gravity uses more than the cores
        plan = self.plan(**{"feature.default": "openmp:4"})
        self.assertIn("feature.idle_cores", self.codes(plan, "warning"))

    def test_gpu_features(self):
        plan = self.plan(**{"feature.storm": "gpu"})
        self.assertIn("gpu.none", self.codes(plan, "error"))
        gpu = [two_socket_partition("gpu", gpus=2)]
        plan = self.plan(gpu, **{"feature.storm": "gpu"})
        self.assertTrue(plan.ok, [i.message for i in plan.errors])
        self.assertIn("--with-gpu", plan.build_command)
        self.assertIn("--gres=gpu:2", plan.run_script)
        self.assertIn("CUDA_VISIBLE_DEVICES", plan.bind_script)
        plan = self.plan(gpu, **{"feature.storm": "gpu:2"})       # 2 ranks x 2 GPUs on 2-GPU nodes: shared
        self.assertTrue(plan.ok)
        self.assertIn("gpu.shared", self.codes(plan, "warning"))
        self.assertEqual(plan.layout.rank_gpus, [[0, 1], [0, 1]])
        self.assertIn("--gres=gpu:2", plan.run_script)
        plan = self.plan(gpu, **{"feature.storm": "gpu:3"})       # one rank, more GPUs than a node
        self.assertIn("gpu.too_many", self.codes(plan, "error"))
        plan = self.plan(gpu)
        self.assertIn("gpu.unused", self.codes(plan, "warning"))

    def test_gpus_asked_without_gpu_features(self):
        gpu = [two_socket_partition("gpu", gpus=2)]
        plan = self.plan(gpu, **{"slurm.gpus_per_task": 1})
        self.assertIn("gpu.no_feature", self.codes(plan, "warning"))
        self.assertIn("--gres=gpu:2", plan.run_script)
        self.assertIn("bind_gpus.sh", plan.run_script)
        self.assertIn("gpu.none", self.codes(self.plan(**{"slurm.gpus_per_task": 1}), "error"))

    def test_memory_without_unit_is_gb(self):
        self.assertEqual(self.plan(**{"slurm.mem_per_rank": "8"}).layout.mem_per_rank_mb, 8192)
        self.assertEqual(self.plan(**{"slurm.mem_per_rank": "1500M"}).layout.mem_per_rank_mb, 1500)
        self.assertIn("--mem=16384M", self.plan(**{"slurm.mem_per_rank": "8"}).run_script)

    def test_collection_then_modules(self):
        plan = self.plan()                                  # the site's default collection
        self.assertIn("module restore default", plan.run_script)
        self.assertEqual(plan.mpi_module, "openmpi/4.1.6/gcc/12.3.0")
        plan = self.plan(**{"modules": "openmpi/5.0.1/gcc/12.2.0"})  # an added MPI replaces the collection's
        self.assertEqual(plan.mpi_module, "openmpi/5.0.1/gcc/12.2.0")
        self.assertIn("module is-loaded openmpi/5.0.1/gcc/12.2.0 || module load openmpi/5.0.1/gcc/12.2.0",
                      plan.run_script)
        plan = self.plan(**{"module_collection": "none"})
        self.assertNotIn("module restore", plan.run_script)
        self.assertIn("modules.no_mpi", self.codes(plan, "warning"))
        old = JobSpec.from_dict({"mpi": {"module": "openmpi/5.0.1/gcc/12.2.0"}, "modules": ["hdf5"]})
        self.assertEqual(old.modules, ["openmpi/5.0.1/gcc/12.2.0", "hdf5"])  # specs from before collections

    def test_multinode_gpu_warning(self):
        gpu = [two_socket_partition("gpu", gpus=2)]
        plan = self.plan(gpu, **{"feature.storm": "gpu", "slurm.nodes": 2})
        self.assertIn("gpu.multinode", self.codes(plan, "warning"))
        self.assertIn("btl self,vader,tcp", plan.run_script)
        self.assertNotIn("gpu.multinode", self.codes(self.plan(gpu, **{"feature.storm": "gpu"})))

    def test_mixed_partition_plans_on_the_kind_that_fits(self):
        small = NodeType(12, 2, 6, 1, 0, 1, "tesla", 2, ["t1", "t2"])
        big = NodeType(32, 2, 16, 1, 0, 2, "l40s", 2, ["l1", "l2"])
        mixed = [Partition("gpu", True, "UP", "1-00:00:00", 0, 0, 4, [small, big])]
        plan = self.plan(mixed, **{"feature.storm": "gpu", "slurm.ntasks": 2, "slurm.cpus_per_task": 6,
                                   "slurm.gpus_per_task": 1})
        self.assertTrue(plan.ok, [i.message for i in plan.errors])
        self.assertEqual(plan.layout.node["gpus"], 2)              # not the 1-GPU nodes, where ranks would share
        self.assertNotIn("gpu.shared", self.codes(plan))
        self.assertIn("partition.node_types", self.codes(plan, "note"))
        plan = self.plan(mixed, **{"feature.storm": "gpu", "slurm.ntasks": 6, "slurm.cpus_per_task": 6})
        self.assertIn("layout.oversubscribed", self.codes(plan, "error"))  # fits nowhere: errors on the largest

    def test_arguments(self):
        plan = self.plan(**{"arg.n": "48", "arg.octant": "true", "arg.motion": "lagrangian", "args": "--x 1"})
        self.assertTrue(plan.ok, [i.message for i in plan.errors])
        self.assertIn('--motion lagrangian --n 48 --octant --x 1', plan.run_script)
        plan = self.plan(**{"arg.output": "$HOME/out dir"})
        self.assertIn('--output "$HOME/out dir"', plan.run_script)
        codes = self.codes(self.plan(**{"arg.n": "4.5", "arg.nope": "1"}), "error")
        self.assertEqual({"args.invalid", "args.unknown"}, codes & {"args.invalid", "args.unknown"})

    def test_limits_and_layout_errors(self):
        partition = two_socket_partition(max_time=7200)
        self.assertIn("time.too_long", self.codes(self.plan([partition], **{"slurm.time": "03:00:00"}), "error"))
        self.assertIn("memory.too_much", self.codes(self.plan(**{"slurm.mem_per_rank": "40G"}), "error"))
        self.assertIn("layout.empty_node", self.codes(self.plan(**{"slurm.nodes": 3, "slurm.ntasks": 2,
                                                                   "slurm.ntasks_per_node": 2}), "error"))
        self.assertIn("layout.uneven", self.codes(self.plan(**{"slurm.nodes": 2, "slurm.ntasks": 3}), "warning"))
        self.assertIn("modules.missing", self.codes(self.plan(**{"modules": "openmpi/9"}), "error"))
        self.assertIn("modules.collection_missing", self.codes(self.plan(**{"module_collection": "nope"}), "error"))
        self.assertIn("partition.missing", self.codes(self.plan(**{"slurm.partition": "nope"}), "error"))

    def test_exclusive_by_default(self):
        self.assertIn("#SBATCH --exclusive", self.plan().run_script)
        self.assertNotIn("--exclusive", self.plan(**{"slurm.exclusive": "false"}).run_script)

    def test_serial_build(self):
        plan = self.plan(**{"build.config": "gnuRelease"})
        self.assertTrue(plan.ok, plan.errors)
        self.assertFalse(plan.parallel)
        self.assertEqual(plan.layout.ntasks, 1)
        self.assertEqual(plan.layout.cpus_per_task, 16)  # the helper's cpus_per_task=0: the whole node
        self.assertNotIn("mpirun", plan.run_script)
        self.assertIn("layout.serial_build", self.codes(self.plan(**{"build.config": "gnuRelease",
                                                                     "slurm.ntasks": "4"}), "error"))

    def test_time(self):
        plan = self.plan()
        self.assertNotIn("--time", plan.run_script)
        self.assertIn("--time=00:10:00", plan.build_script)
        self.assertIn("#SBATCH --time=02:00:00", self.plan(**{"slurm.time": "02:00:00"}).run_script)
        self.assertIn("time.invalid", self.codes(self.plan(**{"slurm.time": "soon"}), "error"))

    def test_mail(self):
        plan = self.plan(**{"mail.enabled": "true", "mail.user": "me@example.org"})
        self.assertIn("#SBATCH --mail-type=END,FAIL", plan.run_script)
        self.assertIn("#SBATCH --mail-user=me@example.org", plan.run_script)
        self.assertIn("#SBATCH --mail-type=FAIL", plan.build_script)
        self.assertNotIn("--mail", self.plan().run_script)
        self.assertIn("mail.type", self.codes(self.plan(**{"mail.enabled": "true", "mail.types": "SOMETIMES"}),
                                              "error"))

    def test_account_and_qos(self):
        self.assertIn("account.not_allowed", self.codes(self.plan(**{"slurm.account": "other"}), "error"))
        self.assertIn("qos.not_allowed", self.codes(self.plan(**{"slurm.qos": "vip"}), "error"))
        big = [two_socket_partition(cores_per_socket=8)]
        big[0].node_types[0].count = 100
        big[0].total_nodes = 100
        self.assertIn("qos.limit", self.codes(self.plan(big, **{"slurm.nodes": "65"}), "error"))  # 65 x 16 > 1024

    def test_constraint(self):
        plan = self.plan(**{"slurm.constraint": "d26g", "slurm.nodes": "2"})
        self.assertTrue(plan.ok, plan.errors)
        self.assertIn("#SBATCH --constraint=d26g", plan.run_script)
        self.assertFalse(self.plan(**{"slurm.constraint": "d26g", "slurm.nodes": "3"}).ok)  # 2 such nodes
        self.assertTrue(self.plan(**{"slurm.constraint": "d26g|l20g", "slurm.nodes": "3"}).ok)
        self.assertIn("constraint.unknown", self.codes(self.plan(**{"slurm.constraint": "a100"}), "error"))

    def test_stale_collection(self):
        self.assertIn("modules.collection_stale", self.codes(self.plan(module_collection="old"), "error"))

    def test_scripts(self):
        plan = self.plan(**{"env.RICH_OUTPUT_DIR": "{job_dir}/out", "build.where": "separate"})
        self.assertIn(f'export RICH_OUTPUT_DIR="{plan.job_dir}/out"', plan.run_script)
        self.assertIn("--build-subdir=runner-RMTV", plan.build_script)
        self.assertIn(f"{plan.job_dir}/rich", plan.run_script)
        self.assertIn("module restore default", plan.run_script)


if __name__ == "__main__":
    unittest.main()
