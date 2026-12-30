from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from threading import Thread
import unittest
from unittest.mock import patch


AUTOMATION_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = AUTOMATION_DIR.parent
REPO_DIR = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Automation.AutoVerify import (
    build_parser,
    forward_model,
    run_verification,
    run_vnnlib_verification,
)
from DPLL import AndProp, InequProp, Prop, parse_prop
from DPLL_T import dpll_t_detailed
from GenericNNEncoding import load_nn_model
from Automation.ModelInspector import _interpret_input_preprocessing, inspect_custom, inspect_model
from Automation.PropertyBuilder import (
    build_postcondition,
    build_precondition,
    infer_expected_from_outputs,
)
from BoundDerivation import BoundDeps, derive_bounds
from Reluplex import FEATURES, feature_options, reluplex
from Simplex import DRIFT_CHECK_AT_EXIT, build_tableau, simplex
from Automation.SolverStatus import SolverLimitReached, SolverResult, SolverStatus
from Automation.VnnlibParser import (
    VnnlibDimensionError,
    VnnlibParseError,
    parse_vnnlib_file,
    parse_vnnlib_text,
)


def inequalities(prop: Prop):
    if isinstance(prop, InequProp):
        return [prop]
    if isinstance(prop, AndProp):
        return inequalities(prop.p) + inequalities(prop.q)
    return []


class PropertyBuilderTests(unittest.TestCase):
    def test_standard_onnx_preprocessing_is_extracted(self):
        steps = [
            {
                "op": "Max",
                "data_input_index": 0,
                "constants": [{"values": [0.0, -10.0]}],
            },
            {
                "op": "Min",
                "data_input_index": 0,
                "constants": [{"values": [20.0, 30.0]}],
            },
            {
                "op": "Sub",
                "data_input_index": 0,
                "constants": [{"values": [10.0, 5.0]}],
            },
            {
                "op": "Div",
                "data_input_index": 0,
                "constants": [{"values": [2.0, 5.0]}],
            },
        ]
        preprocessing = _interpret_input_preprocessing(steps, 2)
        self.assertEqual(preprocessing["domain"]["lower"], [0.0, -10.0])
        self.assertEqual(preprocessing["domain"]["upper"], [20.0, 30.0])
        self.assertEqual(preprocessing["normalization"]["mean"], [10.0, 5.0])
        self.assertEqual(preprocessing["normalization"]["scale"], [2.0, 5.0])

    def test_per_feature_epsilon_is_clipped_to_domain(self):
        input_spec = {
            "space": "model",
            "domain": {"lower": [0.0, -2.0], "upper": [1.0, 2.0]},
        }
        case = {"center": [0.1, 1.5], "epsilon": [0.2, 1.0]}
        prop, lower, upper = build_precondition(["x0", "x1"], input_spec, case)
        self.assertEqual(lower, [0.0, 0.5])
        self.assertEqual(upper, [0.30000000000000004, 2.0])
        self.assertEqual(len(inequalities(prop)), 4)

    def test_raw_bounds_are_normalized(self):
        input_spec = {
            "space": "raw",
            "normalization": {"mean": [10.0, 100.0], "scale": [2.0, 20.0]},
        }
        case = {"lower": [8.0, 80.0], "upper": [12.0, 140.0]}
        _, lower, upper = build_precondition(["x0", "x1"], input_spec, case)
        self.assertEqual(lower, [-1.0, -1.0])
        self.assertEqual(upper, [1.0, 2.0])

    def test_binary_margin(self):
        positive = build_postcondition(
            ["y"], {"type": "binary", "threshold": 0.5, "margin": 0.2}, 1
        )
        negative = build_postcondition(
            ["y"], {"type": "binary", "threshold": 0.5, "margin": 0.2}, 0
        )
        self.assertEqual(positive.b, 0.7)
        self.assertEqual(dict(negative.coeffs), {"y": -1.0})
        self.assertAlmostEqual(negative.b, -0.3)

    def test_multiclass_argmax_and_argmin(self):
        argmax = build_postcondition(
            ["y0", "y1", "y2"],
            {"type": "multiclass", "decision": "argmax", "margin": 0.1},
            1,
        )
        argmin = build_postcondition(
            ["y0", "y1", "y2"],
            {"type": "multiclass", "decision": "argmin", "margin": 0.1},
            1,
        )
        self.assertEqual(len(inequalities(argmax)), 2)
        self.assertEqual(dict(inequalities(argmax)[0].coeffs)["y1"], 1.0)
        self.assertEqual(dict(inequalities(argmin)[0].coeffs)["y1"], -1.0)

    def test_multilabel_supports_per_output_threshold_and_margin(self):
        post = build_postcondition(
            ["y0", "y1"],
            {
                "type": "multilabel",
                "threshold": [0.0, 1.0],
                "margin": [0.1, 0.2],
            },
            [1, 0],
        )
        atoms = inequalities(post)
        self.assertEqual([atom.b for atom in atoms], [0.1, -0.8])

    def test_regression_target_tolerance(self):
        post = build_postcondition(
            ["y0", "y1"],
            {"type": "regression", "tolerance": [0.5, 1.0]},
            [2.0, 4.0],
        )
        self.assertEqual(len(inequalities(post)), 4)

    def test_center_prediction_is_explicitly_inferred(self):
        self.assertEqual(
            infer_expected_from_outputs(
                {"type": "multiclass", "decision": "argmax"}, [0.1, 0.8, 0.2]
            ),
            1,
        )


class SolverStatusTests(unittest.TestCase):
    def test_sat_is_distinguished(self):
        result = dpll_t_detailed(
            parse_prop("ineq(1,x,0)"), timeout_seconds=1.0
        )
        self.assertEqual(result.status, SolverStatus.SAT)

    def test_unsat_is_distinguished(self):
        result = dpll_t_detailed(
            parse_prop("ineq(1,x,1) and ineq(-1,x,0)"),
            timeout_seconds=1.0,
        )
        self.assertEqual(result.status, SolverStatus.UNSAT)

    def test_theory_conflict_blocks_signed_literals(self):
        result = dpll_t_detailed(
            parse_prop(
                "(ineq(1,x,1) and not ineq(1,x,0)) "
                "or (ineq(1,x,1) and ineq(1,x,0))"
            ),
            max_rounds=10,
            timeout_seconds=1.0,
        )
        self.assertEqual(result.status, SolverStatus.SAT)

    def test_false_theory_literals_do_not_short_circuit_unsat(self):
        result = dpll_t_detailed(
            parse_prop(
                "(not ineq(1,x,0) and not ineq(-1,x,0)) "
                "or (not ineq(1,x,0) and ineq(-1,x,0))"
            ),
            max_rounds=10,
            timeout_seconds=1.0,
        )
        self.assertEqual(result.status, SolverStatus.SAT)

    def test_negated_relu_is_unknown_instead_of_false_unsat(self):
        # x=1, y=0은 y != ReLU(x)를 만족하므로 이 식은 SAT이다. negated
        # ReLU를 지원하지 않는 동안에는 적어도 UNSAT으로 오판하면 안 된다.
        result = dpll_t_detailed(
            parse_prop(
                "not relu(x,y) and ineq(1,x,1) and ineq(-1,y,0)"
            ),
            max_rounds=10,
            timeout_seconds=1.0,
        )
        self.assertEqual(result.status, SolverStatus.UNKNOWN)
        self.assertEqual(result.reason, "NEGATED_RELU_UNSUPPORTED")

    def test_dpll_t_round_limit_is_unknown(self):
        result = dpll_t_detailed(
            parse_prop("ineq(1,x,0)"),
            max_rounds=0,
            timeout_seconds=1.0,
        )
        self.assertEqual(result.status, SolverStatus.UNKNOWN)
        self.assertEqual(result.reason, "DPLL_T_ROUND_LIMIT")

    def test_timeout_is_unknown(self):
        result = dpll_t_detailed(
            parse_prop("ineq(1,x,0)"), timeout_seconds=0.0
        )
        self.assertEqual(result.status, SolverStatus.UNKNOWN)
        self.assertEqual(result.reason, "TIMEOUT")

    def test_legacy_dpll_t_does_not_silently_map_unknown_to_unsat(self):
        from DPLL_T import dpll_t

        with self.assertRaises(SolverLimitReached) as context:
            dpll_t(parse_prop("ineq(1,x,0)"), max_rounds=0)
        self.assertEqual(context.exception.reason, "DPLL_T_ROUND_LIMIT")

    def test_simplex_iteration_limit_is_unknown(self):
        tableau = build_tableau(
            [("s", {"x": 1.0})],
            {"s": (1.0, float("inf")), "x": (float("-inf"), float("inf"))},
        )
        with self.assertRaises(SolverLimitReached) as context:
            simplex(tableau, max_iter=0, report_unknown=True)
        self.assertEqual(context.exception.reason, "SIMPLEX_ITERATION_LIMIT")

    def test_reluplex_recursion_limit_is_unknown(self):
        with self.assertRaises(SolverLimitReached) as context:
            reluplex([], {}, [], max_recursion=-1, report_unknown=True)
        self.assertEqual(context.exception.reason, "RELUPLEX_RECURSION_LIMIT")


class VnnlibParserTests(unittest.TestCase):
    def setUp(self):
        self.substitutions = {
            "X_0": "x0",
            "X_1": "x1",
            "Y_0": "y0",
            "Y_1": "y1",
        }

    def test_linear_arithmetic_is_converted_to_inequality(self):
        text = """
        (declare-const X_0 Real)
        (declare-const X_1 Real)
        (assert (<= (+ (* 2 X_0) (- X_1) 3) 10))
        """
        document = parse_vnnlib_text(text, self.substitutions)
        atoms = inequalities(document.formula)
        self.assertEqual(len(atoms), 1)
        self.assertEqual(dict(atoms[0].coeffs), {"x0": -2.0, "x1": 1.0})
        self.assertEqual(atoms[0].b, -7.0)

    def test_boolean_output_property_and_declarations(self):
        text = """
        (declare-const X_0 Real)
        (declare-const X_1 Real)
        (declare-const Y_0 Real)
        (declare-const Y_1 Real)
        (assert (and (>= X_0 0) (<= X_0 1)))
        (assert (or (<= Y_0 Y_1) (>= Y_0 2)))
        """
        document = parse_vnnlib_text(text, self.substitutions)
        self.assertEqual(document.assertion_count, 2)
        self.assertEqual(document.input_variables, ("X_0", "X_1"))
        self.assertEqual(document.output_variables, ("Y_0", "Y_1"))

    def test_gzip_vnnlib_is_supported(self):
        import gzip
        import tempfile

        text = """
        (declare-const X_0 Real)
        (declare-const X_1 Real)
        (declare-const Y_0 Real)
        (declare-const Y_1 Real)
        (assert (>= X_0 0))
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "property.vnnlib.gz"
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(text)
            document = parse_vnnlib_file(str(path), self.substitutions, model_dimensions=(2, 2))
        self.assertEqual(document.assertion_count, 1)

    def test_model_dimensions_are_checked_before_substituting_variables(self):
        text = (PROJECT_DIR / "Automation" / "SmokeTest" / "xor_relu_split.vnnlib").read_text(encoding="utf-8")
        for dimensions, model_counts in (((1, 1), "입력 1개·출력 1개"), ((2, 0), "입력 2개·출력 0개")):
            with self.subTest(dimensions=dimensions), self.assertRaisesRegex(
                VnnlibDimensionError, f"모델은 {model_counts}, VNNLIB는 입력 2개·출력 1개"
            ):
                parse_vnnlib_text(text, {}, model_dimensions=dimensions)

    def test_nonlinear_expression_is_rejected(self):
        text = """
        (declare-const X_0 Real)
        (declare-const X_1 Real)
        (assert (>= (* X_0 X_1) 0))
        """
        with self.assertRaises(VnnlibParseError):
            parse_vnnlib_text(text, self.substitutions)


class AutomationIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = PROJECT_DIR / "xor_network.bin"

    @staticmethod
    def xor_spec():
        return {
            "model_contract": {"input_size": 2, "output_size": 1},
            "input": {
                "space": "model",
                "domain": {"lower": [0.0, 0.0], "upper": [1.0, 1.0]},
                "epsilon": 0.02,
            },
            "output": {
                "type": "binary",
                "threshold": 0.0,
                "margin": 0.0001,
            },
            "property": {"reference": "expected"},
            "cases": [
                {"name": "xor_00", "center": [0.0, 0.0], "expected": 0},
                {"name": "xor_01", "center": [0.0, 1.0], "expected": 1},
                {"name": "xor_10", "center": [1.0, 0.0], "expected": 1},
                {"name": "xor_11", "center": [1.0, 1.0], "expected": 0},
            ],
        }

    def test_custom_model_inspection(self):
        info = inspect_custom(str(self.model_path))
        self.assertEqual(info.layer_sizes, [2, 2, 1])
        self.assertEqual(info.relu_count, 2)

    @unittest.skipUnless(importlib.util.find_spec("onnx"), "onnx package is not installed")
    def test_acas_onnx_preprocessing_is_detected(self):
        path = PROJECT_DIR / "Onnx" / "ACASXU_experimental_v2a_1_1.onnx"
        info = inspect_model(str(path))
        self.assertEqual(info.layer_sizes, [5, 50, 50, 50, 50, 50, 50, 5])
        self.assertEqual(info.input_preprocessing["domain"]["lower"][0], 0.0)
        self.assertAlmostEqual(
            info.input_preprocessing["normalization"]["mean"][0],
            19791.091,
            places=2,
        )

    @unittest.skipUnless(importlib.util.find_spec("onnx"), "onnx package is not installed")
    def test_legacy_onnx_initializer_inputs_are_not_data_inputs(self):
        import tempfile
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        import numpy as np

        data_input = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])
        # 구형 ONNX 형식을 재현하기 위해 initializer W를 graph.input에도 등록한다.
        weight_input = helper.make_tensor_value_info("W", TensorProto.FLOAT, [2, 1])
        output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1])
        weight = numpy_helper.from_array(
            np.array([[1.0], [2.0]], dtype=np.float32), "W"
        )
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["X", "W"], ["Y"])],
            "legacy_initializer_input",
            [data_input, weight_input],
            [output],
            [weight],
        )
        onnx_model = helper.make_model(graph)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.onnx"
            onnx.save(onnx_model, path)
            info = inspect_model(str(path))

        self.assertEqual(info.layer_sizes, [2, 1])

    def test_forward_model(self):
        model = load_nn_model(str(self.model_path))
        self.assertLess(forward_model(model, [0.0, 0.0])[0], 0.0)
        self.assertGreater(forward_model(model, [0.0, 1.0])[0], 0.0)

    def test_xor_spec_dry_run(self):
        result = run_verification(
            str(self.model_path), self.xor_spec(), dry_run=True
        )
        self.assertEqual(len(result["cases"]), 4)
        self.assertTrue(all(case["status"] == "DRY_RUN" for case in result["cases"]))

    def test_auto_verify_maps_unsat_to_verified(self):
        solver_result = SolverResult(
            status=SolverStatus.UNSAT,
            reason="BOOLEAN_UNSAT",
            rounds=3,
            elapsed_seconds=0.1,
        )
        with patch("Automation.AutoVerify.dpll_t_detailed", return_value=solver_result):
            result = run_verification(str(self.model_path), self.xor_spec())
        self.assertTrue(all(case["status"] == "VERIFIED" for case in result["cases"]))
        self.assertEqual(result["cases"][0]["solver"]["status"], "UNSAT")

    def test_auto_verify_maps_limit_to_unknown(self):
        solver_result = SolverResult(
            status=SolverStatus.UNKNOWN,
            reason="TIMEOUT",
            rounds=7,
            elapsed_seconds=1.0,
        )
        with patch("Automation.AutoVerify.dpll_t_detailed", return_value=solver_result):
            result = run_verification(str(self.model_path), self.xor_spec())
        self.assertTrue(all(case["status"] == "UNKNOWN" for case in result["cases"]))
        self.assertEqual(result["cases"][0]["solver"]["reason"], "TIMEOUT")

    def test_xor_wrong_expected_label_returns_counterexample(self):
        spec = {
            "model_contract": {"input_size": 2, "output_size": 1},
            "input": {
                "space": "model",
                "domain": {"lower": [0.0, 0.0], "upper": [1.0, 1.0]},
            },
            "output": {"type": "binary", "threshold": 0.0, "margin": 0.0},
            "property": {"reference": "expected"},
            "cases": [
                {
                    "name": "known_wrong_label",
                    "center": [0.0, 0.0],
                    "epsilon": 0.0,
                    "expected": 1,
                }
            ],
        }
        result = run_verification(str(self.model_path), spec)
        case = result["cases"][0]
        self.assertEqual(case["status"], "COUNTEREXAMPLE")
        self.assertEqual(case["counterexample"]["input_declared_space"], [0.0, 0.0])

    def test_xor_vnnlib_unsafe_region_returns_counterexample(self):
        import tempfile

        text = """
        (declare-const X_0 Real)
        (declare-const X_1 Real)
        (declare-const Y_0 Real)
        (assert (= X_0 0))
        (assert (= X_1 0))
        (assert (<= Y_0 0))
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "xor_unsafe.vnnlib"
            path.write_text(text, encoding="utf-8")
            result = run_vnnlib_verification(str(self.model_path), str(path),
                                             visualization_output_dir=str(Path(directory) / "output"),
                                             reluplex_options={"lp_engine": "native"})
            saved = json.loads(Path(result["result_path"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["visualization"]["mode"], "off")
            self.assertEqual(saved["verification_status"], "SAT")
            self.assertEqual(saved["decided_at"], saved["visualization"]["finished_at"])
            self.assertEqual(saved["solver"]["round_details"][-1]["result"], "THEORY_SAT")
            self.assertIn("RELU_SPLITS", saved["solver"]["theory_stats"])
            self.assertIn("SIMPLEX_PIVOTS", saved["solver"]["theory_stats"])
            self.assertFalse(list(Path(result["result_path"]).parent.rglob("*.jsonl")))
        self.assertEqual(result["status"], "COUNTEREXAMPLE")
        self.assertEqual(
            result["counterexample"]["input_declared_space"], [0.0, 0.0]
        )

    def test_visualization_cli_uses_combined_mode_and_rejects_removed_flags(self):
        args = build_parser().parse_args([
            "verify-vnnlib",
            "--model", "model.bin",
            "--vnnlib", "property.vnnlib",
            "--visualization-mode", "both",
        ])
        self.assertEqual(args.visualization_mode, "both")

        for removed_flag in ("--realtime-visualization", "--feedback-visualization"):
            with self.assertRaises(SystemExit):
                build_parser().parse_args([
                    "verify-vnnlib",
                    "--model", "model.bin",
                    "--vnnlib", "property.vnnlib",
                    removed_flag,
                ])

    def test_visualization_cli_accepts_relu_only_realtime_panel(self):
        args = build_parser().parse_args([
            "verify-vnnlib",
            "--model", "model.bin",
            "--vnnlib", "property.vnnlib",
            "--visualization-mode", "realtime",
            "--panels", "relu",
            "--realtime-refresh-ms", "50",
            "--realtime-playback-ms", "750",
        ])
        self.assertEqual(args.realtime_panels, ["relu"])
        self.assertEqual(args.realtime_refresh_ms, 50)
        self.assertEqual(args.realtime_playback_ms, 750)

    def test_mechanism_panels_are_independent_in_all_modes(self):
        import json
        import tempfile
        text = '''(declare-const X_0 Real) (declare-const X_1 Real)
        (declare-const Y_0 Real) (assert (= X_0 0)) (assert (= X_1 0)) (assert (<= Y_0 0))'''
        for mode in ('realtime', 'feedback', 'both'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                prop = root / 'property.vnnlib'
                prop.write_text(text, encoding='utf-8')
                result = run_vnnlib_verification(
                    str(self.model_path), str(prop), visualization_mode=mode,
                    realtime_panels=['mechanisms'],
                    visualization_output_dir=str(root / 'run'),
                )
                mechanism = Path(result['solver_mechanisms_output'])
                self.assertTrue(mechanism.exists())
                html = mechanism.read_text(encoding='utf-8')
                data = json.loads(html.split('const INITIAL_DATA = ', 1)[1].split(';', 1)[0])
                self.assertEqual(set(data['panels']), {'bounds', 'backjump', 'numerical', 'underapprox'})
                self.assertNotIn('relu_search_tree_output', result)
                self.assertNotIn('split_heatmap_output', result)
                self.assertNotIn('relu_feedback_output', result)
                if mode != 'feedback':
                    realtime = result['visualization']['realtime']
                    self.assertEqual(realtime['panel_outputs'], {})
                    dashboard = Path(realtime['dashboard_output'])
                    self.assertNotEqual(dashboard, mechanism)
                    page = dashboard.read_text(encoding='utf-8')
                    self.assertIn('id="solver-mechanisms-dashboard"', page)
                    self.assertNotIn('id="relu-tree-dashboard"', page)
                    self.assertNotIn('image_output', realtime)
                    self.assertNotIn('RUNNING', data['status'])

    def test_visualization_cli_accepts_grouped_mechanisms(self):
        args = build_parser().parse_args([
            'verify-vnnlib', '--model', 'model.bin', '--vnnlib', 'property.vnnlib',
            '--panels', 'mechanisms',
        ])
        self.assertEqual(args.realtime_panels, ['mechanisms'])

    def test_realtime_frame_is_reset_before_model_encoding(self):
        import Automation.AutoVerify as auto_verify
        import tempfile

        text = """
        (declare-const X_0 Real)
        (declare-const X_1 Real)
        (declare-const Y_0 Real)
        (assert (= X_0 0))
        (assert (= X_1 0))
        (assert (<= Y_0 0))
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            property_path = root / "xor_unsafe.vnnlib"
            solver_log = root / "solver.jsonl"
            solver_realtime = root / "solver_realtime.png"
            dpll_image = root / "solver_realtime_dpll_theory.png"
            property_path.write_text(text, encoding="utf-8")
            solver_log.write_text('{"event":"old-run"}\n', encoding="utf-8")
            dpll_image.write_bytes(b"old-run-image")

            observed = {}
            original_encode_nn = auto_verify.encode_nn

            def observe_initial_frame(*args, **kwargs):
                observed["log"] = solver_log.read_text(encoding="utf-8")
                observed["image"] = dpll_image.read_bytes()
                return original_encode_nn(*args, **kwargs)

            with patch(
                "Automation.AutoVerify.encode_nn",
                side_effect=observe_initial_frame,
            ):
                run_vnnlib_verification(
                    str(self.model_path),
                    str(property_path),
                    visualization_mode="realtime",
                    realtime_panels=["dpll-theory"],
                    solver_progress_log_output=str(solver_log),
                    solver_realtime_output=str(solver_realtime),
                )

            initial_events = [json.loads(line) for line in observed["log"].splitlines()]
            self.assertEqual([event["event"] for event in initial_events], ["run_context"])
            self.assertEqual(initial_events[0]["witness_context"]["model_name"], self.model_path.name)
            self.assertTrue(observed["image"].startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertNotEqual(observed["image"], b"old-run-image")

    def test_both_mode_writes_realtime_and_feedback_outputs(self):
        import tempfile

        text = """
        (declare-const X_0 Real)
        (declare-const X_1 Real)
        (declare-const Y_0 Real)
        (assert (= X_0 0))
        (assert (= X_1 0))
        (assert (<= Y_0 0))
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            property_path = root / "xor_unsafe.vnnlib"
            realtime_log = root / "realtime.jsonl"
            realtime_image = root / "realtime.png"
            feedback_image = root / "feedback.png"
            solver_log = root / "solver.jsonl"
            solver_realtime = root / "solver_realtime.png"
            solver_feedback = root / "solver_feedback.png"
            property_path.write_text(text, encoding="utf-8")

            with patch("Automation.LogAnalysisLauncher.start_analysis_bridge",
                       return_value={"status": "unavailable", "reason": "missing_key"}), \
                    patch("Automation.LogAnalysisLauncher.webbrowser.open") as open_browser:
                result = run_vnnlib_verification(
                    str(self.model_path),
                    str(property_path),
                    realtime_visualization=True,
                    feedback_visualization=True,
                    open_realtime_view=True,
                    realtime_panels=["relu"],
                    realtime_log_output=str(realtime_log),
                    realtime_split_output=str(realtime_image),
                    split_heatmap_output=str(feedback_image),
                    solver_progress_log_output=str(solver_log),
                    solver_realtime_output=str(solver_realtime),
                    solver_feedback_output=str(solver_feedback),
                )

            self.assertEqual(result["visualization"]["mode"], "both")
            self.assertTrue(realtime_log.exists())
            self.assertTrue(realtime_image.exists())
            self.assertTrue(feedback_image.exists())
            self.assertFalse(solver_log.exists())
            for name in ("dpll_theory", "simplex"):
                self.assertFalse(
                    solver_realtime.with_name(
                        f"{solver_realtime.stem}_{name}{solver_realtime.suffix}"
                    ).exists()
                )
            self.assertTrue(realtime_image.with_suffix(".html").exists())
            self.assertFalse(solver_realtime.with_suffix(".html").exists())
            for name in ("dpll_theory", "simplex"):
                self.assertFalse(
                    solver_realtime.with_name(
                        f"{solver_realtime.stem}_{name}.html"
                    ).exists()
                )
                self.assertFalse(
                    solver_feedback.with_name(
                        f"{solver_feedback.stem}_{name}{solver_feedback.suffix}"
                    ).exists()
                )
            self.assertFalse(solver_feedback.with_suffix(".json").exists())
            self.assertIn("realtime", result["visualization"])
            self.assertEqual(
                set(result["visualization"]["realtime"]["panel_outputs"]),
                {"relu"},
            )
            self.assertEqual(
                result["visualization"]["realtime"]["dashboard_output"],
                str(realtime_image.with_suffix(".html")),
            )
            self.assertEqual(
                result["visualization"]["realtime"]["opened_panels"], ["relu"]
            )
            open_browser.assert_called_once_with(
                realtime_image.with_suffix(".html").resolve().as_uri(), new=2
            )
            self.assertIn("feedback", result["visualization"])
            self.assertIn("split_summary", result)
            self.assertNotIn("solver_progress_summary", result)

    def test_relu_only_realtime_skips_solver_progress_visualization(self):
        import tempfile

        text = """
        (declare-const X_0 Real)
        (declare-const X_1 Real)
        (declare-const Y_0 Real)
        (assert (= X_0 0))
        (assert (= X_1 0))
        (assert (<= Y_0 0))
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            property_path = root / "xor_unsafe.vnnlib"
            realtime_log = root / "realtime.jsonl"
            realtime_image = root / "realtime.png"
            solver_log = root / "solver.jsonl"
            solver_realtime = root / "solver_realtime.png"
            property_path.write_text(text, encoding="utf-8")

            result = run_vnnlib_verification(
                str(self.model_path),
                str(property_path),
                realtime_visualization=True,
                realtime_panels=["relu"],
                realtime_log_output=str(realtime_log),
                realtime_split_output=str(realtime_image),
                solver_progress_log_output=str(solver_log),
                solver_realtime_output=str(solver_realtime),
            )

            self.assertTrue(realtime_log.exists())
            self.assertTrue(realtime_image.exists())
            self.assertTrue(realtime_image.with_suffix(".html").exists())
            self.assertFalse(solver_log.exists())
            for name in ("dpll_theory", "simplex"):
                self.assertFalse(
                    solver_realtime.with_name(
                        f"{solver_realtime.stem}_{name}{solver_realtime.suffix}"
                    ).exists()
                )
                self.assertFalse(
                    solver_realtime.with_name(
                        f"{solver_realtime.stem}_{name}.html"
                    ).exists()
                )
            realtime_result = result["visualization"]["realtime"]
            self.assertEqual(set(realtime_result["panel_outputs"]), {"relu"})
            self.assertNotIn("solver_progress", realtime_result)


class SimplexDriftTests(unittest.TestCase):
    def test_drifted_row_is_restored_instead_of_false_unsat(self):
        inf = float("inf")
        tableau = build_tableau(
            [("s", {"x": 1.0, "y": 1.0})],
            {"s": (3.0, inf), "x": (0.0, 1.0), "y": (0.0, 5.0)},
        )
        # 피벗 오차가 쌓여 계수 부호가 뒤집힌 상황을 흉내 낸다 (원래 식은 s = x + y).
        # 틀어진 row(s = x - y)로는 s >= 3을 만들 수 없어 거짓 UNSAT이 나온다.
        tableau.rows[0].coeffs["y"] = -1.0
        # 검사 없이 피벗이 오래 쌓인 tableau 계보라고 둔다
        tableau.pivots_since_check = DRIFT_CHECK_AT_EXIT
        stats = {}
        assign, sat = simplex(tableau, stats=stats)
        self.assertTrue(sat)
        self.assertGreaterEqual(stats.get("SIMPLEX_RESTORES", 0), 1)
        self.assertAlmostEqual(assign["s"], assign["x"] + assign["y"])
        self.assertGreaterEqual(assign["s"], 3.0 - 1e-9)

    def test_clean_solve_does_not_restore(self):
        inf = float("inf")
        tableau = build_tableau(
            [
                ("s1", {"x": 1.0, "y": 1.0}),
                ("s2", {"x": 2.0, "y": -1.0}),
                ("s3", {"x": -1.0, "y": 3.0}),
            ],
            {
                "s1": (2.0, inf), "s2": (-inf, 1.5), "s3": (1.0, 8.0),
                "x": (-5.0, 5.0), "y": (-5.0, 5.0),
            },
        )
        tableau.pivots_since_check = DRIFT_CHECK_AT_EXIT
        stats = {}
        _assign, sat = simplex(tableau, stats=stats)
        self.assertTrue(sat)
        self.assertEqual(stats.get("SIMPLEX_RESTORES", 0), 0)
        self.assertGreater(stats.get("SIMPLEX_DRIFT_CHECKS", 0), 0)
        self.assertLess(stats.get("SIMPLEX_MAX_DRIFT", 0.0), 1e-12)

    def test_incremental_state_hash_matches_full_recompute(self):
        """순환 감지용 상태 해시를 피벗마다 증분 갱신한 값이 정확해야 한다."""
        import Simplex as simplex_module

        previous = simplex_module._CHECK_STATE_HASH
        simplex_module._CHECK_STATE_HASH = True
        try:
            for seed in range(10):
                rows, bounds, relus, _forward, _theta = _random_relu_problem(seed)
                reluplex(rows, dict(bounds), relus, max_recursion=100)
        finally:
            simplex_module._CHECK_STATE_HASH = previous


def _random_relu_problem(seed, n_in=2, layers=(4, 4)):
    """작은 무작위 ReLU 네트워크 + 입력 박스 + 출력 하한 속성.

    출력 하한 theta는 격자에서 본 최댓값 근처로 잡아 SAT/UNSAT이 섞이게 한다.
    """
    import itertools
    import random

    inf = float("inf")
    rng = random.Random(seed)
    rows, bounds, relus, net = [], {}, [], []
    prev = [f"x{i}" for i in range(n_in)]
    for var in prev:
        bounds[var] = (-1.0, 1.0)
    for layer, width in enumerate(layers):
        weights = [[rng.uniform(-1, 1) for _ in prev] for _ in range(width)]
        biases = [rng.uniform(-0.5, 0.5) for _ in range(width)]
        net.append((weights, biases))
        current = []
        for j in range(width):
            z, h = f"z{layer}_{j}", f"h{layer}_{j}"
            coeffs = {z: 1.0}
            for p, w in zip(prev, weights[j]):
                coeffs[p] = -w
            rows.append((f"s_{z}", coeffs))
            bounds[f"s_{z}"] = (biases[j], biases[j])
            bounds[z] = (-inf, inf)
            bounds[h] = (-inf, inf)
            relus.append((z, h))
            current.append(h)
        prev = current
    out_w = [rng.uniform(-1, 1) for _ in prev]
    out_b = rng.uniform(-0.2, 0.2)
    coeffs = {"o": 1.0}
    for p, w in zip(prev, out_w):
        coeffs[p] = -w
    rows.append(("s_o", coeffs))
    bounds["s_o"] = (out_b, out_b)

    def forward(xs):
        act = list(xs)
        for weights, biases in net:
            act = [
                max(0.0, sum(w * a for w, a in zip(row, act)) + b)
                for row, b in zip(weights, biases)
            ]
        return sum(w * a for w, a in zip(out_w, act)) + out_b

    grid = [i / 10 for i in range(-10, 11)]
    values = [forward(p) for p in itertools.product(grid, repeat=n_in)]
    hi, lo = max(values), min(values)
    theta = hi + rng.choice([-0.3, -0.05, 0.02, 0.1, 0.3]) * (hi - lo + 1e-3)
    bounds["o"] = (theta, inf)
    return rows, bounds, relus, forward, theta


class SearchBoundDerivationTests(unittest.TestCase):
    def test_search_derivation_agrees_with_plain_search(self):
        """탐색 중 경계 유도를 켜도 SAT/UNSAT 판정은 그대로여야 한다."""
        fired = 0
        nodes_plain = nodes_derived = 0
        for seed in range(40):
            rows, bounds, relus, forward, theta = _random_relu_problem(seed)
            plain_stats = {}
            _model, plain_sat = reluplex(
                rows, dict(bounds), relus,
                derive_in_search=False, stats=plain_stats, max_recursion=100,
            )
            nodes_plain += plain_stats.get("SEARCH_NODES", 0)
            for mode, pivot_tighten in (
                ("original", False), ("tableau", False), ("both", False), ("both", True),
            ):
                with self.subTest(seed=seed, mode=mode, pivot_tighten=pivot_tighten):
                    stats = {}
                    model, sat = reluplex(
                        rows, dict(bounds), relus,
                        derive_in_search=True, search_derive_rows=mode,
                        pivot_tighten=pivot_tighten,
                        stats=stats, max_recursion=100,
                    )
                    self.assertEqual(sat, plain_sat)
                    if sat:
                        xs = [model["x0"], model["x1"]]
                        self.assertTrue(all(-1 - 1e-7 <= x <= 1 + 1e-7 for x in xs))
                        self.assertGreaterEqual(forward(xs), theta - 1e-6)
                    else:
                        # 닫힌 가지들의 2^-depth 합이 정확히 1 = 탐색 공간 전체를 닫았다
                        self.assertEqual(stats.get("CLOSED_MEASURE"), 1.0)
                    if mode == "both" and not pivot_tighten:
                        nodes_derived += stats.get("SEARCH_NODES", 0)
                        if stats.get("SEARCH_DERIVE_FIXED", 0) or stats.get(
                            "UNSAT_LEAVES_DERIVE", 0
                        ):
                            fired += 1
        self.assertGreater(fired, 0)
        self.assertLess(nodes_derived, nodes_plain)


class BackjumpTests(unittest.TestCase):
    """충돌 분석과 백점프. 원인 마스크의 비트 i = 깊이 i의 분기 결정."""

    @staticmethod
    def _two_row_problem():
        # s = a + b >= 3 은 a, b <= 1 이라 불가능하다. t = c 는 무관한 row다.
        inf = float("inf")
        rows = [("s", {"a": 1.0, "b": 1.0}), ("t", {"c": 1.0})]
        bounds = {
            "s": (3.0, inf), "a": (0.0, 1.0), "b": (0.0, 1.0),
            "t": (-inf, inf), "c": (0.0, 5.0),
        }
        # a, b, c의 상한은 각각 깊이 2, 4, 3의 분기에서 나왔다고 둔다
        deps = BoundDeps(hi={"a": 1 << 2, "b": 1 << 4, "c": 1 << 3})
        return rows, bounds, deps

    def test_derive_conflict_names_only_the_bounds_it_used(self):
        rows, bounds, deps = self._two_row_problem()
        _bounds, _fixed, infeasible = derive_bounds(rows, bounds, [], deps=deps)
        self.assertTrue(infeasible)
        # c의 상한(깊이 3)은 모순과 무관하므로 원인에 들면 안 된다
        self.assertEqual(deps.conflict, (1 << 2) | (1 << 4))

    def test_simplex_unsat_conflict_is_the_blocking_row(self):
        import copy

        rows, bounds, deps = self._two_row_problem()
        tableau = build_tableau(rows, bounds)
        tableau.deps = deps
        for tighten in (False, True):
            with self.subTest(tighten_bounds=tighten):
                t = copy.deepcopy(tableau)
                _assign, sat = simplex(t, tighten_bounds=tighten)
                self.assertFalse(sat)
                self.assertEqual(t.conflict, (1 << 2) | (1 << 4))

    def test_backjump_keeps_verdicts_and_skips_only_unsat_branches(self):
        """백점프를 켜도 판정이 같고, 건너뛴 가지는 실제로 풀어 보면 모두 UNSAT이다.

        check_backjump=True는 건너뛸 가지를 실제로 풀어 SAT이면 AssertionError를 낸다.
        시드 36, 45, 46에서 백점프가 일어난다.
        """
        checked = 0
        for seed in range(60):
            rows, bounds, relus, forward, theta = _random_relu_problem(seed)
            _model, plain_sat = reluplex(
                rows, dict(bounds), relus, backjump=False, max_recursion=100,
            )
            for check in (False, True):
                with self.subTest(seed=seed, check=check):
                    stats = {}
                    model, sat = reluplex(
                        rows, dict(bounds), relus, backjump=True,
                        check_backjump=check, stats=stats, max_recursion=100,
                    )
                    self.assertEqual(sat, plain_sat)
                    if sat:
                        self.assertGreaterEqual(
                            forward([model["x0"], model["x1"]]), theta - 1e-6
                        )
                    else:
                        # 건너뛴 가지도 닫힌 것으로 세므로 합이 정확히 1이어야 한다
                        self.assertEqual(stats.get("CLOSED_MEASURE"), 1.0)
                    checked += stats.get("BACKJUMP_CHECKED", 0)
        self.assertGreater(checked, 0)


class FullTightenTests(unittest.TestCase):
    """LP 한 번 안에서 N피벗마다 하는 tableau 전체 경계 강화."""

    def test_full_tightening_finds_conflict_in_untouched_row(self):
        # a = x + y >= 1은 풀 수 있고, c = z + w >= 5는 z, w <= 1이라 불가능하다.
        # simplex는 이름순으로 a부터 고치므로, 첫 피벗 뒤 전체 강화가 아직 손대지
        # 않은 c의 row에서 모순을 먼저 본다.
        inf = float("inf")
        rows = [("a", {"x": 1.0, "y": 1.0}), ("c", {"z": 1.0, "w": 1.0})]
        bounds = {
            "a": (1.0, inf), "c": (5.0, inf),
            "x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0), "w": (0.0, 1.0),
        }
        for every, expect_full in ((0, 0), (1, 1)):
            with self.subTest(full_tighten_every=every):
                stats = {}
                _assign, sat = simplex(
                    build_tableau(rows, bounds), stats=stats,
                    tighten_bounds=True, full_tighten_every=every,
                )
                self.assertFalse(sat)
                self.assertEqual(stats.get("SIMPLEX_FULL_TIGHTEN_UNSAT", 0), expect_full)

    def test_full_tightening_keeps_verdicts(self):
        fired = 0
        for seed in range(40):
            rows, bounds, relus, forward, theta = _random_relu_problem(seed)
            _model, plain_sat = reluplex(rows, dict(bounds), relus, max_recursion=100)
            for every in (1, 5):
                with self.subTest(seed=seed, full_tighten_every=every):
                    stats = {}
                    model, sat = reluplex(
                        rows, dict(bounds), relus, full_tighten_every=every,
                        stats=stats, max_recursion=100,
                    )
                    self.assertEqual(sat, plain_sat)
                    if sat:
                        self.assertGreaterEqual(
                            forward([model["x0"], model["x1"]]), theta - 1e-6
                        )
                    else:
                        self.assertEqual(stats.get("CLOSED_MEASURE"), 1.0)
                    fired += stats.get("SIMPLEX_FULL_TIGHTEN", 0)
        self.assertGreater(fired, 0)


class UnderApproximationTests(unittest.TestCase):
    """과소근사 (논문 부록 IV): 먼저 좁힌 문제를 풀고, 반례가 없으면 원래 문제를 푼다."""

    def test_counterexample_outside_under_approximation_is_still_found(self):
        # o1 = x + z1 + z2 <= -0.003, o2 = x - z1 - z2 <= -0.003 을 더하면 x <= -0.003
        # 이지만 구간 계산으로는 보이지 않는다. 반례는 ReLU가 꺼진 x in [-0.008, -0.003]
        # 에만 있는데, eps=0.01 과소근사는 하한 -0.008을 0으로 올려 켜짐으로 고정한다.
        inf = float("inf")
        rows = [
            ("o1", {"x": 1.0, "z1": 1.0, "z2": 1.0}),
            ("o2", {"x": 1.0, "z1": -1.0, "z2": -1.0}),
        ]
        bounds = {
            "o1": (-inf, -0.003), "o2": (-inf, -0.003), "x": (-0.008, 1.0),
            "z1": (-1.0, 1.0), "z2": (-1.0, 1.0), "y": (-inf, inf),
        }
        stats = {}
        model, sat = reluplex(rows, dict(bounds), [("x", "y")], under_approx=0.01, stats=stats)
        self.assertEqual(stats.get("UA_FIXED"), 1)
        self.assertEqual(stats.get("UA_RESULT_UNSAT"), 1)   # 좁힌 문제에는 반례가 없다
        self.assertTrue(sat)                                 # 원래 문제에서 다시 찾는다
        self.assertLessEqual(model["x"], -0.003 + 1e-9)
        self.assertAlmostEqual(model["y"], 0.0)

    def test_under_approximation_keeps_verdicts(self):
        found_early = 0
        for seed in range(40):
            rows, bounds, relus, forward, theta = _random_relu_problem(seed)
            _model, plain_sat = reluplex(rows, dict(bounds), relus, max_recursion=100)
            for eps in (0.05, 0.2):
                with self.subTest(seed=seed, under_approx=eps):
                    stats = {}
                    model, sat = reluplex(
                        rows, dict(bounds), relus, under_approx=eps,
                        stats=stats, max_recursion=100,
                    )
                    self.assertEqual(sat, plain_sat)
                    if sat:
                        self.assertGreaterEqual(
                            forward([model["x0"], model["x1"]]), theta - 1e-6
                        )
                    else:
                        # 원래 탐색의 닫은 비율만 센다 (과소근사 단계는 증명이 아니다)
                        self.assertEqual(stats.get("CLOSED_MEASURE"), 1.0)
                    found_early += stats.get("UA_RESULT_SAT", 0)
        self.assertGreater(found_early, 0)

    def test_search_without_any_forced_fix_is_not_repeated(self):
        """eps가 너무 작아 아무것도 고정하지 않으면 과소근사 탐색이 곧 원래 탐색이다.

        그 결과(UNSAT 포함)를 그대로 쓰고 원래 탐색을 다시 하지 않아야 한다.
        """
        exact_unsat = 0
        for seed in range(20):
            rows, bounds, relus, _forward, _theta = _random_relu_problem(seed)
            plain = {}
            _model, plain_sat = reluplex(rows, dict(bounds), relus, stats=plain, max_recursion=100)
            with self.subTest(seed=seed):
                stats = {}
                _model, sat = reluplex(
                    rows, dict(bounds), relus, under_approx=1e-12, stats=stats,
                    max_recursion=100,
                )
                self.assertEqual(sat, plain_sat)
                self.assertEqual(stats.get("UA_FIXED", 0), 0)
                self.assertEqual(stats.get("SEARCH_NODES"), plain.get("SEARCH_NODES"))
                # 루트 경계 유도만으로 끝난 문제는 과소근사 단계가 돌지 않는다
                if not sat and stats.get("UA_RESULT_UNSAT"):
                    self.assertEqual(stats.get("UA_EXACT"), 1)
                    self.assertEqual(stats.get("CLOSED_MEASURE"), 1.0)
                    exact_unsat += 1
        self.assertGreater(exact_unsat, 0)


class FeatureSwitchTests(unittest.TestCase):
    """논문 구현 기법 4가지를 켜고 끄는 스위치 (기능별 비교 실험용)."""

    def test_feature_names_map_to_reluplex_arguments(self):
        none = feature_options("none")
        self.assertFalse(none["derive_bound"] or none["derive_in_search"] or none["pivot_tighten"])
        self.assertEqual(none["full_tighten_every"], 0)
        self.assertFalse(none["backjump"] or none["numeric_safeguards"])
        self.assertEqual(none["under_approx"], 0.0)
        everything = feature_options("all", under_approx_eps=0.2)
        self.assertTrue(everything["derive_bound"] and everything["backjump"])
        self.assertTrue(everything["numeric_safeguards"])
        self.assertEqual(everything["under_approx"], 0.2)
        self.assertEqual(feature_options("bound, backjump, numeric"), feature_options("default"))
        self.assertEqual(feature_options(FEATURES), everything | {"under_approx": 0.1})
        with self.assertRaises(ValueError):
            feature_options("bound,typo")

    def test_default_features_match_reluplex_defaults(self):
        import inspect

        defaults = {
            name: param.default
            for name, param in inspect.signature(reluplex).parameters.items()
        }
        for name, value in feature_options("default").items():
            self.assertEqual(defaults[name], value, name)

    def test_every_single_feature_setting_keeps_verdicts(self):
        settings = ["none", "bound", "backjump", "numeric", "underapprox", "all"]
        for seed in range(20):
            rows, bounds, relus, forward, theta = _random_relu_problem(seed)
            _model, expected = reluplex(rows, dict(bounds), relus, max_recursion=100)
            for setting in settings:
                with self.subTest(seed=seed, features=setting):
                    stats = {}
                    model, sat = reluplex(
                        rows, dict(bounds), relus, max_recursion=100, stats=stats,
                        **feature_options(setting),
                    )
                    self.assertEqual(sat, expected)
                    if sat:
                        self.assertGreaterEqual(
                            forward([model["x0"], model["x1"]]), theta - 1e-6
                        )
                    else:
                        self.assertEqual(stats.get("CLOSED_MEASURE"), 1.0)


def _importable(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


class LpEngineTests(unittest.TestCase):
    @unittest.skipUnless(_importable("swiglpk"), "swiglpk 없음")
    def test_glpk_close_requires_owner_and_deletes_only_once(self):
        import swiglpk
        from LpEngines import GlpkCore, GlpkEngine

        for engine_type in (GlpkCore, GlpkEngine):
            with self.subTest(engine=engine_type.__name__):
                engine = engine_type()
                errors = []

                def close_elsewhere():
                    try:
                        engine.close()
                    except RuntimeError as exc:
                        errors.append(str(exc))

                with patch.object(swiglpk, "glp_delete_prob", wraps=swiglpk.glp_delete_prob) as delete:
                    thread = Thread(target=close_elsewhere)
                    thread.start()
                    thread.join()
                    delete.assert_not_called()
                    self.assertEqual(len(errors), 1)
                    engine.close()
                    engine.close()
                    delete.assert_called_once()

    """노드 LP를 바깥 엔진(자체 simplex 통제군 / GLPK / Z3)에 맡기는 경로."""

    def _engines(self):
        from LpEngines import ENGINES

        available = {"simplex": True, "glpk": _importable("swiglpk"), "z3": _importable("z3")}
        return [name for name in ENGINES if available.get(name, False)]

    def test_engine_merges_equalities_and_frees_absent_rows(self):
        from LpEngines import make_engine

        inf = float("inf")
        # x + y = 2 를 >= 두 개로 (DPLL_T가 등식을 넣는 방식)
        rows = [("s1", {"x": 1.0, "y": 1.0}), ("s2", {"x": -1.0, "y": -1.0})]
        for name in self._engines():
            with self.subTest(engine=name):
                engine = make_engine(name, {"max_iter": 1000})
                bounds = {"s1": (2.0, inf), "s2": (-2.0, inf), "x": (0.0, 1.0), "y": (0.0, 0.5)}
                self.assertIsNone(engine.solve(rows, bounds))       # x + y <= 1.5
                bounds["y"] = (0.0, 1.0)
                sol = engine.solve(rows, bounds)
                self.assertIsNotNone(sol)
                self.assertAlmostEqual(sol["x"] + sol["y"], 2.0, places=9)
                self.assertAlmostEqual(sol["s1"], 2.0, places=9)
                self.assertAlmostEqual(sol["s2"], -2.0, places=9)
                # 이번 호출에 없는 row(s1, s2)는 제약이 아니다
                sol = engine.solve([("s3", {"x": 1.0})], {"s3": (0.0, 0.25),
                                                          "x": (0.0, 1.0), "y": (0.0, 0.0)})
                self.assertIsNotNone(sol)
                self.assertLessEqual(sol["x"], 0.25 + 1e-9)
                self.assertEqual(sol["y"], 0.0)
                with self.assertRaises(ValueError):
                    engine.solve([("s1", {"x": 2.0})], bounds)       # 같은 head, 다른 식

    def test_engines_keep_verdicts(self):
        for seed in range(20):
            rows, bounds, relus, forward, theta = _random_relu_problem(seed)
            _model, expected = reluplex(rows, dict(bounds), relus, max_recursion=100)
            for name in self._engines():
                modes = ("oracle",) if name == "simplex" else ("core", "oracle")
                for mode, setting in [(m, s) for m in modes for s in ("default", "none", "all")]:
                    with self.subTest(seed=seed, engine=name, mode=mode, features=setting):
                        stats = {}
                        model, sat = reluplex(
                            rows, dict(bounds), relus, max_recursion=100, stats=stats,
                            lp_engine=name, lp_mode=mode, **feature_options(setting),
                        )
                        self.assertEqual(sat, expected)
                        if sat:
                            self.assertGreaterEqual(
                                forward([model["x0"], model["x1"]]), theta - 1e-6
                            )
                        else:
                            self.assertEqual(stats.get("CLOSED_MEASURE"), 1.0)
                        if stats.get("LP_CALLS"):
                            self.assertEqual(stats.get("LP_ENGINE"), f"{name}-{mode}")

    @unittest.skipUnless(_importable("swiglpk"), "swiglpk 없음")
    def test_glpk_core_imports_a_consistent_tableau(self):
        """GLPK가 푼 기저의 표를 가져온 tableau가 원래 등식·경계를 만족하는가."""
        from LpEngines import GlpkCore
        from Simplex import build_tableau

        for seed in range(10):
            rows, bounds, _relus, _forward, _theta = _random_relu_problem(seed)
            for tighten in (False, True):
                with self.subTest(seed=seed, tighten=tighten):
                    tableau = build_tableau(rows, dict(bounds))
                    sol, sat = GlpkCore().simplex(tableau, tighten_bounds=tighten,
                                                  full_tighten_every=3)
                    if not sat:
                        continue
                    self.assertEqual(len(tableau.rows), len(rows))
                    for row in tableau.rows:      # 반올림 잡음 계수가 남지 않았다
                        mags = [abs(c) for c in row.coeffs.values()]
                        if mags:
                            self.assertGreater(min(mags), 1e-12 * max(mags))
                    for row in tableau.rows:      # 표 row가 값에서 성립
                        expected = sum(c * sol[v] for v, c in row.coeffs.items())
                        self.assertAlmostEqual(sol[row.basic_var], expected, places=7)
                    for head, terms in rows:      # 원래 등식도 성립
                        expected = sum(c * sol[v] for v, c in terms.items())
                        self.assertAlmostEqual(sol[head], expected, places=7)
                    for var, b in tableau.bounds.items():
                        self.assertGreaterEqual(sol[var], b.lower - 1e-7)
                        self.assertLessEqual(sol[var], b.upper + 1e-7)

    @unittest.skipUnless(_importable("swiglpk"), "swiglpk 없음")
    def test_glpk_basis_extract_pivots_to_glpk_basis(self):
        """extract="basis"(카츠 방식): 우리 tableau를 GLPK 기저로 피벗한 결과가 맞는 tableau다."""
        import copy
        from LpEngines import GlpkCore, _pivot_touched
        from Simplex import _pivot, build_tableau

        for seed in range(10):
            rows, bounds, _relus, _forward, _theta = _random_relu_problem(seed)
            # 피벗 계산은 Simplex._pivot과 같다(잡음 계수 정리만 더한다)
            tab = build_tableau(rows, dict(bounds))
            for k, row in enumerate(tab.rows):
                if row.coeffs:
                    xi = max(row.coeffs, key=lambda v: abs(row.coeffs[v]))
                    ref = copy.deepcopy(tab)
                    _pivot(ref, xi, row.basic_var)
                    _pivot_touched(tab.rows, k, xi)
                    for mine, theirs in zip(tab.rows, ref.rows):
                        self.assertEqual(mine.basic_var, theirs.basic_var)
                        for v in set(mine.coeffs) | set(theirs.coeffs):
                            self.assertAlmostEqual(mine.coeffs.get(v, 0.0),
                                                   theirs.coeffs.get(v, 0.0), places=12)
                    break
            for tighten in (False, True):
                with self.subTest(seed=seed, tighten=tighten):
                    tableau = build_tableau(rows, dict(bounds))
                    stats = {}
                    core = GlpkCore(extract="basis")
                    sol, sat = core.simplex(tableau, tighten_bounds=tighten,
                                            full_tighten_every=3, stats=stats)
                    if not sat:
                        continue
                    if not stats.get("GLPK_ADOPT_FALLBACK") and not stats.get("GLPK_ADOPT_SKIPPED"):
                        m = core.glp.glp_get_num_rows(core.lp)
                        glpk_basis = {core._name(core.glp.glp_get_bhead(core.lp, i), m)
                                      for i in range(1, m + 1)}
                        self.assertEqual(set(tableau.basic_vars), glpk_basis)
                    basic = set(tableau.basic_vars)
                    for row in tableau.rows:
                        self.assertFalse(basic & set(row.coeffs))
                        expected = sum(c * sol[v] for v, c in row.coeffs.items())
                        self.assertAlmostEqual(sol[row.basic_var], expected, places=7)
                    for head, terms in rows:
                        expected = sum(c * sol[v] for v, c in terms.items())
                        self.assertAlmostEqual(sol[head], expected, places=7)
                    for var, b in tableau.bounds.items():
                        self.assertGreaterEqual(sol[var], b.lower - 1e-7)
                        self.assertLessEqual(sol[var], b.upper + 1e-7)

    def test_incremental_derive_is_identical(self):
        """incremental 경계 유도는 경계·확정 ReLU·모순·원인 마스크가 원래와 똑같다."""
        import random
        from BoundDerivation import BoundDeps

        for seed in range(30):
            rows, bounds, relus, _forward, _theta = _random_relu_problem(seed)
            rng = random.Random(seed)
            # 분기로 좁아진 노드처럼: 경계 몇 개를 좁히고 원인 비트를 붙인다
            node = dict(bounds)
            lo_m, hi_m = {}, {}
            for x, _y in rng.sample(list(relus), k=min(2, len(relus))):
                lo, hi = node.get(x, (-float("inf"), float("inf")))
                bit = 1 << rng.randint(1, 5)
                if rng.random() < 0.5:
                    node[x] = (max(lo, 0.0), hi); lo_m[x] = bit
                else:
                    node[x] = (lo, min(hi, 0.0)); hi_m[x] = bit
            for passes in (20, 2):
                with self.subTest(seed=seed, passes=passes):
                    out = []
                    for inc in (False, True):
                        deps = BoundDeps(lo_m, hi_m)
                        b, fixed, inf = derive_bounds(rows, dict(node), relus, deps=deps,
                                                      max_passes=passes, incremental=inc)
                        out.append((b, list(fixed.items()), inf, deps.lo, deps.hi,
                                    deps.conflict, deps.fixed))
                    self.assertEqual(out[0], out[1])

    def test_derive_options_keep_verdicts(self):
        for seed in range(20):
            rows, bounds, relus, forward, theta = _random_relu_problem(seed)
            _model, expected = reluplex(rows, dict(bounds), relus, max_recursion=100)
            for passes in (20, 1):
                with self.subTest(seed=seed, passes=passes):
                    model, sat = reluplex(
                        rows, dict(bounds), relus, max_recursion=100,
                        **feature_options("bound,backjump,numeric"), check_backjump=True,
                        derive_incremental=True, search_derive_passes=passes,
                    )
                    self.assertEqual(sat, expected)
                    if sat:
                        self.assertGreaterEqual(forward([model["x0"], model["x1"]]), theta - 1e-6)

    @unittest.skipUnless(_importable("swiglpk"), "swiglpk 없음")
    def test_glpk_basis_extract_keeps_verdicts(self):
        for seed in range(20):
            rows, bounds, relus, forward, theta = _random_relu_problem(seed)
            _model, expected = reluplex(rows, dict(bounds), relus, max_recursion=100)
            with self.subTest(seed=seed):
                stats = {}
                model, sat = reluplex(
                    rows, dict(bounds), relus, max_recursion=100, stats=stats,
                    lp_engine="glpk", glpk_extract="basis",
                    **feature_options("bound,backjump,numeric"), check_backjump=True,
                )
                self.assertEqual(sat, expected)
                if sat:
                    self.assertGreaterEqual(forward([model["x0"], model["x1"]]), theta - 1e-6)

    def test_default_solver_is_best_setting(self):
        """기본값 = 전남대_reluplex 최고 설정: 기법 ①②③ + GLPK 코어 + 기저 맞추기."""
        import inspect
        from Reluplex import DEFAULT_FEATURES
        from visualization.VisualizationMode import solver_variant_name
        params = inspect.signature(reluplex).parameters
        self.assertEqual(DEFAULT_FEATURES, ("bound", "backjump", "numeric"))
        self.assertEqual((params["lp_engine"].default, params["lp_mode"].default,
                          params["glpk_extract"].default, params["backjump"].default),
                         ("glpk", None, "basis", True))
        self.assertEqual(solver_variant_name(None), "glpk-core-basis")

    @unittest.skipUnless(_importable("swiglpk"), "swiglpk 없음")
    def test_glpk_row_error_only_for_imported_rows(self):
        """row 오차는 GLPK에서 표 row를 가져온 tableau에만 붙인다(row_error="auto").
        "basis"는 우리 피벗만 거치므로 안 붙이고, "full"과 "always"는 붙인다.
        한 번 가져온 tableau의 자식도 붙인다. 어느 쪽이든 판정은 같다."""
        import copy
        from LpEngines import GlpkCore
        from Simplex import build_tableau

        rows, bounds, relus, forward, theta = _random_relu_problem(0)
        for extract, row_error, want in (("basis", "auto", False), ("full", "auto", True),
                                         ("basis", "always", True)):
            with self.subTest(extract=extract, row_error=row_error):
                tableau = build_tableau(rows, dict(bounds))
                core = GlpkCore(extract=extract, row_error=row_error)
                self.assertFalse(core.needs_row_error(tableau) and row_error == "auto")
                stats = {}
                _sol, sat = core.simplex(tableau, stats=stats)
                self.assertTrue(sat)
                if stats.get("GLPK_ADOPT_FALLBACK"):
                    continue
                self.assertEqual(core.needs_row_error(tableau), want)
                self.assertEqual(core.needs_row_error(copy.deepcopy(tableau)), want)
        for seed in range(20):
            rows, bounds, relus, forward, theta = _random_relu_problem(seed)
            verdicts = set()
            for row_error in ("auto", "always"):
                stats = {}
                model, sat = reluplex(
                    rows, dict(bounds), relus, max_recursion=100, stats=stats,
                    lp_engine="glpk", glpk_extract="basis", glpk_row_error=row_error,
                    **feature_options("bound,backjump,numeric"), check_backjump=True,
                )
                verdicts.add(sat)
                if sat:
                    self.assertGreaterEqual(forward([model["x0"], model["x1"]]), theta - 1e-6)
            self.assertEqual(len(verdicts), 1, seed)

    def test_inexact_row_error_blocks_noise_division(self):
        """③: GLPK 표 row에 남은 반올림 잡음 계수로 나눠 가짜 모순을 만들지 않는다.

        1_9/φ3(SAT)에서 실제로 나온 row: s203 = -1.000000000000002*s202 - 1.72e-12*s94.
        원래는 s203 = -s202라 s94의 계수는 0이어야 한다. 셋 다 한 점으로 고정된 경계에서
        s94를 이 row로 풀면 2.6e-16 / 1.72e-12로 나눠 가짜 모순이 났다. row 오차 상한을
        붙이면 그만큼 넓혀서 모순이 나지 않고, 진짜 모순은 그대로 잡는다."""
        from LpEngines import _bound_mag, _row_error

        defs = {"s202": {"x1": 1.0}, "s203": {"x1": -1.0}, "s94": {"x2": 1.0}}
        a, b = 0.12810300290584564, -0.013009699992835522
        bounds = {"x1": (a, a), "x2": (b, b), "s202": (a, a), "s203": (-a, -a), "s94": (b, b)}
        tab = {"s202": -1.000000000000002, "s94": -1.72e-12}
        _b, _f, infeasible = derive_bounds([("s203", tab)], dict(bounds), [])
        self.assertTrue(infeasible)          # 오차를 모르면 가짜 모순
        err = _row_error(defs, "s203", tab, _bound_mag(bounds))
        self.assertGreater(err, 0.0)
        self.assertLess(err, 1e-12)
        _b, _f, infeasible = derive_bounds([("s203", tab, err)], dict(bounds), [])
        self.assertFalse(infeasible)
        # 진짜 모순(s203이 s202와 부호가 같다)은 오차를 붙여도 잡는다
        wrong = dict(bounds, s203=(a, a))
        _b, _f, infeasible = derive_bounds([("s203", tab, err)], wrong, [])
        self.assertTrue(infeasible)

    def test_core_conflicts_never_skip_a_sat_branch(self):
        """②: 코어 엔진이 남긴 UNSAT 원인으로 백점프해도 SAT 가지를 건너뛰지 않는다
        (check_backjump는 건너뛸 가지를 실제로 풀어 SAT이면 AssertionError)."""
        from LpEngines import CORES

        available = {"glpk": _importable("swiglpk"), "z3": _importable("z3")}
        for seed in range(20):
            rows, bounds, relus, _forward, _theta = _random_relu_problem(seed)
            _model, expected = reluplex(rows, dict(bounds), relus, max_recursion=100)
            for name in CORES:
                if not available[name]:
                    continue
                with self.subTest(seed=seed, engine=name):
                    stats = {}
                    _m, sat = reluplex(
                        rows, dict(bounds), relus, max_recursion=100, stats=stats,
                        lp_engine=name, **feature_options("bound,backjump,numeric"),
                        check_backjump=True,
                    )
                    self.assertEqual(sat, expected)

    def test_unknown_engine_is_rejected(self):
        rows, bounds, relus, _forward, _theta = _random_relu_problem(0)
        with self.assertRaises(ValueError):
            reluplex(rows, dict(bounds), relus, lp_engine="cplex")
        with self.assertRaises(ValueError):
            reluplex(rows, dict(bounds), relus, lp_engine="simplex", lp_mode="core")
        with self.assertRaises(ValueError):
            reluplex(rows, dict(bounds), relus, lp_engine="glpk", lp_mode="typo")

    def test_cli_passes_lp_engine(self):
        from Automation.AutoVerify import _reluplex_options, build_parser

        args = build_parser().parse_args(
            ["verify-vnnlib", "--model", "m.onnx", "--vnnlib", "p.vnnlib", "--lp-engine", "glpk"]
        )
        options = _reluplex_options(args)
        self.assertEqual(options["lp_engine"], "glpk")
        self.assertEqual(
            {k: v for k, v in options.items() if k != "lp_engine"}, feature_options("default")
        )
        args = build_parser().parse_args(["verify-vnnlib", "--model", "m.onnx", "--vnnlib", "p.vnnlib"])
        self.assertEqual(_reluplex_options(args)["lp_engine"], "glpk")   # 기본값 = 최고 설정


if __name__ == "__main__":
    unittest.main()
