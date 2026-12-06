"""Offline API regressions: pipeline doubles never call an LLM."""
import asyncio
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx

import api_server as api
from src.html_slides import (
    FrontendSlidesError,
    export_html_deck,
    validate_with_playwright,
)


class BackgroundPipelineTests(unittest.TestCase):
    def setUp(self):
        self.original_stdout = sys.stdout
        self.original_key = os.environ.get("OPENAI_API_KEY")
        self.tasks = patch.object(api, "tasks", {})
        self.logs = patch.object(api, "task_logs", {})
        self.tasks.start()
        self.logs.start()
        self.addCleanup(self.tasks.stop)
        self.addCleanup(self.logs.stop)

    def tearDown(self):
        self.assertIs(sys.stdout, self.original_stdout)
        self.assertEqual(os.environ.get("OPENAI_API_KEY"), self.original_key)

    async def generate(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/course/generate",
                json={"course_name": "Offline regression", "exp_name": "offline"},
                headers={"X-OpenAI-API-Key": "offline-test-key"},
            )
            self.assertEqual(response.status_code, 200)
            return api.tasks[response.json()["task_id"]]

    def test_generation_runs_outside_event_loop_and_preserves_logs(self):
        caller_thread = threading.get_ident()

        def pipeline(**kwargs):
            self.assertNotEqual(threading.get_ident(), caller_thread)
            with self.assertRaises(RuntimeError):
                asyncio.get_running_loop()
            self.assertEqual(kwargs["course_name"], "Offline regression")
            self.assertEqual(os.environ["OPENAI_API_KEY"], "offline-test-key")
            print("offline pipeline log")

        with patch.object(api, "run_instructional_design", pipeline):
            task = asyncio.run(self.generate())
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["progress"], 100)
        self.assertIn("offline pipeline log", list(api.task_logs[task["task_id"]].queue))

    def test_visual_failure_remains_failed_at_ten_percent(self):
        with patch.object(
            api, "run_instructional_design",
            side_effect=FrontendSlidesError("synthetic visual overflow"),
        ):
            task = asyncio.run(self.generate())
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["progress"], 10)
        self.assertEqual(task["error"], "synthetic visual overflow")

    def test_api_remains_responsive_and_optimization_waits_for_generation(self):
        entered = threading.Event()
        release = threading.Event()
        optimized = threading.Event()

        def generation(**kwargs):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test timed out waiting for API response")
            self.assertEqual(os.environ["OPENAI_API_KEY"], "offline-test-key")

        def optimization(**kwargs):
            self.assertTrue(release.is_set())
            with self.assertRaises(RuntimeError):
                asyncio.get_running_loop()
            self.assertEqual(os.environ["OPENAI_API_KEY"], "optimization-test-key")
            optimized.set()

        async def exercise():
            generation_task = asyncio.create_task(self.generate())
            optimization_task = None
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                api.tasks["optimization"] = {}
                optimization_task = asyncio.create_task(api.run_optimization_task(
                    "optimization",
                    api.OptimizeRequest(storage_id="offline", user_requirements="offline"),
                    "optimization-test-key",
                ))
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=api.app), base_url="http://test"
                ) as client:
                    response = await asyncio.wait_for(client.get("/health"), 1)
                    self.assertEqual(response.status_code, 200)
                self.assertFalse(optimized.is_set())
            finally:
                release.set()
                await generation_task
                if optimization_task is not None:
                    await optimization_task
            self.assertTrue(optimized.is_set())
            self.assertEqual(api.tasks["optimization"]["status"], "completed")

        with patch.object(api, "run_instructional_design", generation), patch.object(
            api, "run_optimization", optimization
        ):
            asyncio.run(exercise())

    def test_real_playwright_validation_screenshots_and_exports(self):
        # Requires the same Chromium installation as production; do not skip
        # missing browsers or replace the visual validator with a mock.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            html = root / "slides.html"
            html.write_text(
                '<style>.deck-stage{width:1920px;height:1080px}</style>'
                '<div class="deck-stage"><section class="slide visible">'
                '<h1>Offline regression</h1></section></div>'
                '<script>window.__slidesFitted=true;</script>',
                encoding="utf-8",
            )

            def pipeline(**kwargs):
                errors = validate_with_playwright(html, 1)
                if errors:
                    raise FrontendSlidesError("; ".join(errors))
                export_html_deck(
                    html, pdf_path=root / "slides.pdf", pptx_path=root / "slides.pptx"
                )

            with patch.object(api, "run_instructional_design", pipeline):
                task = asyncio.run(self.generate())
            self.assertEqual(task["status"], "completed", task.get("error"))
            self.assertTrue((root / "slides.pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue((root / "slides.pptx").read_bytes().startswith(b"PK"))


if __name__ == "__main__":
    unittest.main()
