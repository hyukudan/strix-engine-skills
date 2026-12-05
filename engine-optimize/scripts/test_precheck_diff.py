#!/usr/bin/env python3
"""Unit tests for precheck_diff.py. Run: python -m unittest test_precheck_diff -v"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import precheck_diff as pc  # noqa: E402

BROKEN = '''diff --git a/src/core/k.hpp b/src/core/k.hpp
--- a/src/core/k.hpp
+++ b/src/core/k.hpp
@@ -10,2 +10,4 @@ void f() {
   int a = 0;
+  std::fprintf(stderr, "rows=%d
+", rows);
+  const char* s = std::getenv("X_SWITCH");
'''

CLEAN = r'''diff --git a/src/core/k.hpp b/src/core/k.hpp
--- a/src/core/k.hpp
+++ b/src/core/k.hpp
@@ -1,1 +1,9 @@
+  std::fprintf(stderr, "rows=%d\n", rows);   // "quoted" in a comment
+  const char q = '"';
+  auto big = 1'000'000;
+  const char* r = R"x(a "raw" string)x";
+  #define LONG "first part \
+second part"
+  /* getenv("not code") */ int x = 1;
+  const char* esc = "a \"b\" c";
+  // std::getenv("in a comment") is fine
diff --git a/include/strix/env_flags.hpp b/include/strix/env_flags.hpp
--- a/include/strix/env_flags.hpp
+++ b/include/strix/env_flags.hpp
@@ -1,1 +1,2 @@
+  return std::getenv(name);
'''


class PrecheckTests(unittest.TestCase):
    def test_broken_newline_and_getenv(self):
        f = pc.check(BROKEN, [], pc.DEFAULT_GETENV_ALLOW)
        kinds = [(k, line) for _, line, k, _ in f]
        self.assertIn(("string", 11), kinds)
        self.assertIn(("string", 12), kinds)   # the orphaned second half opens a literal too
        self.assertIn(("getenv", 13), kinds)
        self.assertEqual(len(f), 3)

    def test_clean_cases(self):
        self.assertEqual(pc.check(CLEAN, [], pc.DEFAULT_GETENV_ALLOW), [])

    def test_forbid_in_code_docs_and_message(self):
        diff = "+++ b/docs/x.md\n@@ -0,0 +1,1 @@\n+Ported from AcmeServe.\n"
        f = pc.check(diff, ["acme"], [], message="Docs: none\nlike acmeserve\n")
        self.assertEqual([(p, k) for p, _, k, _ in f], [("docs/x.md", "forbid"), ("<commit message>", "forbid")])

    def test_non_source_files_skip_string_check(self):
        diff = '+++ b/notes.txt\n@@ -0,0 +1,1 @@\n+he said "hello\n'
        self.assertEqual(pc.check(diff, [], []), [])

    def test_main_exit_codes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.diff")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(BROKEN)
            self.assertEqual(pc.main([p]), 1)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(CLEAN)
            self.assertEqual(pc.main([p]), 0)
            self.assertEqual(pc.main([os.path.join(d, "missing.diff")]), 2)


def _diff(path, start, body, old_start=None):
    """Build a one-hunk diff; body lines carry their ' ' / '+' tag."""
    lines = body.split("\n")
    new = sum(1 for ln in lines if ln[:1] in " +")
    old = sum(1 for ln in lines if ln[:1] in " -")
    return "diff --git a/x b/x\n--- a/x\n+++ %s\n@@ -%d,%d +%d,%d @@\n%s\n" % (
        path, old_start if old_start is not None else start, old, start, new, "\n".join(lines))


def _kinds(findings):
    return [(k, line) for _, line, k, _ in findings]


class ContextLexingTests(unittest.TestCase):
    """Finding 11: the new side is lexed with context across lines."""

    def test_multiline_raw_block_comment_splice_are_clean(self):
        body = "\n".join([
            '+  const char* doc = R"d(',
            '+  call getenv("X") here "unbalanced',
            '+  )d";',
            "+  /* block",
            '+  getenv("Y") "x',
            "+  */ int y = 0;",
            '+  #define S "abc\\',
            '+def"',
            "+  // comment \\",
            '+  getenv("Z") "open',
            "+  int z = 1;"])
        self.assertEqual(pc.check(_diff("b/a.cpp", 1, body), [], []), [])

    def test_multiline_getenv_is_caught(self):
        body = "\n".join([
            "+  const char* a = std::",
            '+      getenv("A");',
            "+  const char* b = getenv",
            '+      ("B");',
            "+  const char* c = std :: getenv (\"C\");"])
        self.assertEqual(_kinds(pc.check(_diff("b/a.cpp", 20, body, 20), [], [])),
                         [("getenv", 20), ("getenv", 22), ("getenv", 24)])

    def test_context_opens_raw_string(self):
        body = "\n".join([
            '   const char* doc = R"d(',
            "   text",
            '+  getenv("inside raw") "x',
            '   )d";',
            '   std::getenv("old, unchanged");'])
        notes = []
        self.assertEqual(pc.check(_diff("b/a.cpp", 10, body), [], [], notes=notes), [])
        self.assertEqual(notes, [])

    def test_broken_string_inside_context(self):
        body = "\n".join(["   int a = 0;", '+  printf("n=%d', '+", n);', "   return a;"])
        self.assertEqual(_kinds(pc.check(_diff("b/a.cpp", 5, body), [], [])), [("string", 6), ("string", 7)])

    def test_no_context_note_and_source_root(self):
        import tempfile
        diff = "+++ b/src/k.cpp\n@@ -2,0 +3,1 @@\n+getenv(\"x\") \"y\n"
        notes = []
        f = pc.check(diff, [], [], notes=notes)
        self.assertEqual(_kinds(f), [("string", 3), ("getenv", 3)])
        self.assertEqual([(p, ln, k) for p, ln, k, _ in notes], [("src/k.cpp", 3, "note")])
        self.assertIn("context unavailable", notes[0][3])
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src"))
            with open(os.path.join(d, "src", "k.cpp"), "w", encoding="utf-8", newline="\n") as fh:
                fh.write('const char* doc = R"d(\ntext\ngetenv("x") "y\n)d";\n')
            notes = []
            self.assertEqual(pc.check(diff, [], [], notes=notes, source_root=d), [])
            self.assertEqual(notes, [])
            with open(os.path.join(d, "src", "k.cpp"), "w", encoding="utf-8") as fh:
                fh.write("int changed;\n")
            notes = []
            self.assertEqual(len(pc.check(diff, [], [], notes=notes, source_root=d)), 2)
            self.assertIn("differs", notes[0][3])


class PpNumberTests(unittest.TestCase):
    """Finding 12: digit separators are part of a pp-number, not char-literal openers."""

    def test_separator_then_getenv(self):
        diff = _diff("b/a.cpp", 1, '+  int n = 1\'000; const char* s = std::getenv("A");')
        self.assertEqual(_kinds(pc.check(diff, [], [])), [("getenv", 1)])

    def test_separator_then_char_literal_then_getenv(self):
        diff = _diff("b/a.cpp", 1, "+  int n = 1'0; char c = 'a'; auto e = 0x1'Fp-3, f = 1e+5'0; getenv(\"B\");")
        self.assertEqual(_kinds(pc.check(diff, [], [])), [("getenv", 1)])

    def test_separator_then_broken_string(self):
        diff = _diff("b/a.cpp", 1, "+  int n = 1'000'000; printf(\"x\n+\");")
        self.assertEqual(_kinds(pc.check(diff, [], [])), [("string", 1), ("string", 2)])


class HeaderParsingTests(unittest.TestCase):
    """Finding 13: hunk counts before header detection; Git-quoted paths."""

    def test_added_line_starting_with_plusplus(self):
        body = "\n".join(["+int a;", "+++ acme counter;", '+  const char* s = getenv("Q");'])
        diff = _diff("b/src/k.cpp", 7, body)
        f = pc.check(diff, ["acme"], [])
        self.assertEqual([(p, ln, k) for p, ln, k, _ in f],
                         [("src/k.cpp", 8, "forbid"), ("src/k.cpp", 9, "getenv")])

    def test_quoted_paths(self):
        diff = ('diff --git "a/dir/na\\303\\257ve.cpp" "b/dir/na\\303\\257ve.cpp"\n'
                '--- "a/dir/na\\303\\257ve.cpp"\n+++ "b/dir/na\\303\\257ve.cpp"\n'
                "@@ -1,0 +4,2 @@\n+int x;\n+  getenv(\"A\");\n"
                '+++ "b/a\\tb \\"q\\" \\\\.cpp"\n@@ -0,0 +1,1 @@\n+printf("x\n')
        f = pc.check(diff, [], [])
        self.assertEqual([(p, ln, k) for p, ln, k, _ in f],
                         [("dir/naïve.cpp", 5, "getenv"), ('a\tb "q" \\.cpp', 1, "string")])
        self.assertEqual(pc.decode_git_path('"b/x\\n.h"'), "b/x\n.h")


if __name__ == "__main__":
    unittest.main()
