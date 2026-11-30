"""Deterministic console logging behavior."""

from __future__ import annotations

import contextlib
import io
import logging
import unittest

from annc_partition.common import log


class LogTests(unittest.TestCase):
    def setUp(self):
        self.buffer = io.StringIO()
        self.addCleanup(self._reset)

    @staticmethod
    def _reset() -> None:
        logger = logging.getLogger(log.LOGGER_NAME)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)
        logger.propagate = True

    def test_default_level_keeps_info_quiet_and_shows_warning(self):
        log.configure(0, stream=self.buffer)
        demo = logging.getLogger("annc_partition.demo")
        demo.info("hidden")
        demo.warning("shown")
        self.assertEqual(self.buffer.getvalue(), "[annc] warning: demo: shown\n")

    def test_verbose_levels_enable_info_and_debug(self):
        log.configure(1, stream=self.buffer)
        demo = logging.getLogger("annc_partition.demo")
        demo.debug("hidden")
        demo.info("shown")
        self.assertEqual(self.buffer.getvalue(), "[annc] info: demo: shown\n")

        self.buffer.seek(0)
        self.buffer.truncate()
        log.configure(2, stream=self.buffer)
        demo.debug("detail")
        self.assertEqual(self.buffer.getvalue(), "[annc] debug: demo: detail\n")

    def test_repeated_configure_does_not_duplicate_lines(self):
        log.configure(1, stream=self.buffer)
        log.configure(1, stream=self.buffer)
        logging.getLogger("annc_partition.demo").info("once")
        self.assertEqual(self.buffer.getvalue().count("once"), 1)

    def test_multiline_records_prefix_every_line(self):
        log.configure(1, stream=self.buffer)
        logging.getLogger("annc_partition.demo").info("first\nsecond")
        self.assertEqual(
            self.buffer.getvalue(),
            "[annc] info: demo: first\n[annc] info: demo: second\n",
        )

    def test_exception_traceback_lines_are_prefixed(self):
        log.configure(1, stream=self.buffer)
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            logging.getLogger("annc_partition.demo").exception("failed")
        lines = self.buffer.getvalue().splitlines()
        self.assertTrue(lines)
        self.assertTrue(all(line.startswith("[annc] ") for line in lines))

    def test_configure_leaves_root_and_foreign_handlers_alone(self):
        package_logger = logging.getLogger(log.LOGGER_NAME)
        package_logger.addHandler(logging.NullHandler())
        foreign = logging.StreamHandler(io.StringIO())
        package_logger.addHandler(foreign)
        root_before = list(logging.getLogger().handlers)

        log.configure(1, stream=self.buffer)

        self.assertEqual(logging.getLogger().handlers, root_before)
        self.assertIn(foreign, package_logger.handlers)
        self.assertFalse(
            any(isinstance(item, logging.NullHandler) for item in package_logger.handlers)
        )

    def test_emit_result_writes_prefixed_stdout_lines(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            log.emit_result("done\nnext")
        self.assertEqual(stdout.getvalue(), "[annc] done\n[annc] next\n")


if __name__ == "__main__":
    unittest.main()
