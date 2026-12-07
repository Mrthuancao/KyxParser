"""Regression snapshots for the models in input/main."""

import json
import sys
import unittest
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR.parent / "AST_parser_2"))

from ast_config import ASTNode
from generator_core import GymnasiumEnvironmentGenerator
from keymaera_parser import KeYmaeraParser


INPUT_DIR = TEST_DIR / "input" / "main"
SNAPSHOT_DIR = TEST_DIR / "output_AST" / "main"
GYM_SNAPSHOT_DIR = TEST_DIR / "output_python" / "main"
INPUT_SUFFIXES = {".txt", ".kyx"}


def input_files():
    return sorted(
        path for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix in INPUT_SUFFIXES
    )


def snapshot_name(path):
    return path.name + ".json"


def ast_snapshot(path):
    def serialize_node(value):
        if isinstance(value, ASTNode):
            return {"_type": type(value).__name__, **vars(value)}
        raise TypeError(f"Cannot serialize {type(value).__name__} in AST")

    model = KeYmaeraParser(path.read_text(encoding="utf-8")).parse()
    return json.dumps(model, default=serialize_node, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def gym_snapshot_name(path):
    return path.name + ".py.txt"


def gym_snapshot(path):
    model = KeYmaeraParser(path.read_text(encoding="utf-8")).parse()
    return GymnasiumEnvironmentGenerator("KeYmaeraEnvironment").generate_environment_code(model)


class ParserRegressionTests(unittest.TestCase):
    maxDiff = None

    def test_main_inputs_match_snapshots(self):
        inputs = input_files()
        self.assertTrue(inputs, f"No model inputs found in {INPUT_DIR}")
        expected_names = {snapshot_name(path) for path in inputs}
        actual_names = {path.name for path in SNAPSHOT_DIR.glob("*.json")}
        self.assertEqual(expected_names, actual_names, "Input and snapshot files must match")

        for path in inputs:
            with self.subTest(input=path.name):
                expected = (SNAPSHOT_DIR / snapshot_name(path)).read_text(encoding="utf-8")
                self.assertEqual(expected, ast_snapshot(path))

    def test_main_inputs_match_generated_environments(self):
        inputs = input_files()
        self.assertTrue(inputs, f"No model inputs found in {INPUT_DIR}")
        expected_names = {gym_snapshot_name(path) for path in inputs}
        actual_names = {path.name for path in GYM_SNAPSHOT_DIR.glob("*.py.txt")}
        self.assertEqual(expected_names, actual_names, "Input and Gym snapshot files must match")

        for path in inputs:
            with self.subTest(input=path.name):
                expected = (GYM_SNAPSHOT_DIR / gym_snapshot_name(path)).read_text(encoding="utf-8")
                actual = gym_snapshot(path)
                compile(actual, path.name + ".py", "exec")
                self.assertEqual(expected, actual)


if __name__ == "__main__":
    if sys.argv[1:] == ["--update-snapshots"]:
        files = input_files()
        if not files:
            raise RuntimeError(f"No model inputs found in {INPUT_DIR}")
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        GYM_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        for path in files:
            (SNAPSHOT_DIR / snapshot_name(path)).write_text(
                ast_snapshot(path), encoding="utf-8", newline="\n"
            )
            code = gym_snapshot(path)
            compile(code, path.name + ".py", "exec")
            (GYM_SNAPSHOT_DIR / gym_snapshot_name(path)).write_text(
                code, encoding="utf-8", newline="\n"
            )
            print(f"Updated snapshots for {path.name}")
    else:
        unittest.main()
