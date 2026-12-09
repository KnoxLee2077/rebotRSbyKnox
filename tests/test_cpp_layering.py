"""Structural and acyclic #include DAG gate for cpp_core/{include,src}.

Pure text/regex check: runs offline without building or importing _rebot_cpp_core.
Enforces the domain split rules documented in docs/ARCHITECTURE.md & cpp_core/README.md:
  1. Every .hpp/.cpp under cpp_core/{include,src} lives in an approved domain subdir.
  2. Local `#include "..."` directives resolve cleanly under `<domain>/<file>` and
     respect the domain DAG:
       common     <- planning <- stream <- teleop <- rt
       common     <- perception
       all        <- bindings
     (No cycles, no stream->teleop back-edge, no perception<->planning/rt cross-edge.)
  3. Compilation firewall invariants:
       * bindings/bindings_common.hpp stays free of Pinocchio/core headers.
       * Perception bindings (vision/spatial3d/geometry3d) never include
         planning/, stream/, teleop/, or rt/.
       * Split RT sub-headers/sources (rt_motor_sink, rt_stream_trace, rt_native_types,
         rt_detail, rt_motor_sink.cpp, rt_stream_trace.cpp, rt_native_estop.cpp,
         rt_native_teach.cpp) stay pybind11-free.
       * Internal *_detail.hpp headers in src/<dom>/ are only included inside src/<dom>/.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CPP_DIR = REPO / "reference" / "reBot-DevArm-Grasp" / "cpp_core"
INC_DIR = CPP_DIR / "include"
SRC_DIR = CPP_DIR / "src"

INCLUDE_DOMAINS = {"common", "planning", "stream", "teleop", "rt", "perception"}
SRC_DOMAINS = {"planning", "stream", "teleop", "rt", "perception", "bindings"}

ALLOWED_DOMAIN_EDGES: dict[str, set[str]] = {
    "common": {"common"},
    "planning": {"common", "planning"},
    "stream": {"common", "planning", "stream"},
    "teleop": {"common", "planning", "stream", "teleop"},
    "rt": {"common", "planning", "stream", "teleop", "rt"},
    "perception": {"common", "perception"},
    "bindings": {"common", "planning", "stream", "teleop", "rt", "perception", "bindings"},
}

PYBIND11_FREE_RT_FILES = {
    "include/rt/rt_motor_sink.hpp",
    "include/rt/rt_stream_trace.hpp",
    "include/rt/rt_native_types.hpp",
    "src/rt/rt_detail.hpp",
    "src/rt/rt_motor_sink.cpp",
    "src/rt/rt_stream_trace.cpp",
    "src/rt/rt_native_estop.cpp",
    "src/rt/rt_native_teach.cpp",
}

PERCEPTION_BINDINGS = {
    "src/bindings/bindings_vision.cpp",
    "src/bindings/bindings_spatial3d.cpp",
    "src/bindings/bindings_geometry3d.cpp",
}

_LOCAL_INC_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
_SYS_INC_RE = re.compile(r'^\s*#\s*include\s+<([^>]+)>', re.MULTILINE)


_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


def _strip_comments(text: str) -> str:
    return _LINE_COMMENT_RE.sub("", _BLOCK_COMMENT_RE.sub("", text))


def _iter_cpp_files() -> list[tuple[str, str, Path]]:
    out: list[tuple[str, str, Path]] = []
    for root_name, root, allowed in (
        ("include", INC_DIR, INCLUDE_DOMAINS),
        ("src", SRC_DIR, SRC_DOMAINS),
    ):
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix not in (".hpp", ".cpp"):
                continue
            rel = p.relative_to(root)
            if len(rel.parts) < 2 or rel.parts[0] not in allowed:
                raise AssertionError(
                    f"{p.relative_to(CPP_DIR)} must live inside one of {sorted(allowed)}"
                )
            out.append((root_name, rel.parts[0], p))
    return out


class CppLayeringTests(unittest.TestCase):
    def test_all_files_registered_and_domain_dag_acyclic(self) -> None:
        files = _iter_cpp_files()
        self.assertGreaterEqual(len(files), 25)

        file_graph: dict[str, set[str]] = {}
        for root_name, src_dom, path in files:
            src_rel = path.relative_to(CPP_DIR).as_posix()
            text = path.read_text(encoding="utf-8")
            deps: set[str] = set()

            for inc in _LOCAL_INC_RE.findall(text):
                self.assertIn("/", inc, f"{src_rel}: local include {inc!r} must use <domain>/<file>")
                dst_dom = inc.split("/", 1)[0]
                self.assertIn(
                    dst_dom,
                    ALLOWED_DOMAIN_EDGES[src_dom],
                    f"forbidden C++ include edge: {src_rel} ({src_dom}) -> {inc} ({dst_dom})",
                )
                cand_inc = INC_DIR / inc
                cand_src = SRC_DIR / inc
                if cand_inc.is_file():
                    dst_path = cand_inc
                    if inc.endswith("_detail.hpp"):
                        self.fail(f"{src_rel}: *_detail.hpp must live under src/, not include/")
                elif cand_src.is_file():
                    dst_path = cand_src
                    self.assertEqual(root_name, "src", f"header {src_rel} cannot include src/ file {inc}")
                    if inc.endswith("_detail.hpp") and dst_dom == "stream":
                        self.assertIn(
                            src_dom,
                            {"stream", "teleop"},
                            f"{src_rel}: internal {inc} may only be included inside src/{{stream,teleop}}/",
                        )
                    elif inc.endswith("_detail.hpp"):
                        self.assertEqual(
                            src_dom,
                            dst_dom,
                            f"{src_rel}: internal {inc} may only be included inside src/{dst_dom}/",
                        )
                else:
                    self.fail(f"{src_rel}: unresolved local include {inc!r}")
                deps.add(dst_path.relative_to(CPP_DIR).as_posix())

            file_graph[src_rel] = deps

        # Strict cycle check (white=0, gray=1, black=2).
        color: dict[str, int] = {}

        def dfs(u: str) -> None:
            color[u] = 1
            for v in sorted(file_graph.get(u, ())):
                c = color.get(v, 0)
                if c == 1:
                    self.fail(f"circular C++ #include detected: {u} -> {v}")
                if c == 0:
                    dfs(v)
            color[u] = 2

        for node in sorted(file_graph):
            if color.get(node, 0) == 0:
                dfs(node)

    def test_bindings_common_and_perception_firewall(self) -> None:
        bc_path = SRC_DIR / "bindings" / "bindings_common.hpp"
        bc_text = bc_path.read_text(encoding="utf-8")
        self.assertEqual(_LOCAL_INC_RE.findall(bc_text), [])
        for sys_inc in _SYS_INC_RE.findall(bc_text):
            self.assertFalse(
                sys_inc.startswith(("pinocchio/", "Eigen/")),
                f"bindings_common.hpp must not include {sys_inc!r}",
            )

        for rel in sorted(PERCEPTION_BINDINGS):
            text = (CPP_DIR / rel).read_text(encoding="utf-8")
            for inc in _LOCAL_INC_RE.findall(text):
                dom = inc.split("/", 1)[0]
                self.assertIn(
                    dom,
                    {"bindings", "common", "perception"},
                    f"{rel}: perception binding leaked heavyweight dep {inc!r}",
                )

    def test_split_rt_files_stay_pybind11_free(self) -> None:
        for rel in sorted(PYBIND11_FREE_RT_FILES):
            path = CPP_DIR / rel
            self.assertTrue(path.is_file(), f"missing split RT file {rel}")
            text = path.read_text(encoding="utf-8")
            for sys_inc in _SYS_INC_RE.findall(text):
                self.assertFalse(
                    sys_inc.startswith("pybind11/"),
                    f"{rel}: must stay pybind11-free, found <{sys_inc}>",
                )
            code_only = _strip_comments(text)
            self.assertNotIn(
                "pybind11",
                code_only,
                f"{rel}: unexpected pybind11 code reference",
            )


if __name__ == "__main__":
    unittest.main()
