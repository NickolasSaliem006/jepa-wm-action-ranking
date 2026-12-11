import json
import unittest

from src.experiments import ROOT, jobs


class StudyTests(unittest.TestCase):
    def test_matched_cohorts_and_factorial_sweep(self):
        study = json.loads((ROOT / "configs/study.json").read_text(encoding="utf-8"))
        matrix = list(jobs(study))
        self.assertEqual(len(matrix), len({job["id"] for job in matrix}))
        for phase, task, count in (("primary", "mw-reach-wall", 100), ("secondary", "mw-reach", 50)):
            group = [job for job in matrix if job["id"].startswith(phase)]
            self.assertEqual({job["planner"]["method"] for job in group if not job["extension"]},
                             {"single", "random", "jepa"})
            self.assertEqual({(job["task"], job["episodes"]) for job in group}, {(task, count)})
            self.assertEqual(len({job["first_seed"] for job in group}), 1)
            self.assertTrue(all(job["requires_compatibility_check"] == (phase == "secondary") for job in group))
        sweep = [job for job in matrix if job["id"].startswith("sweep")]
        self.assertEqual(len(sweep), 9)
        self.assertEqual({(job["planner"]["candidates"], job["planner"]["horizon"]) for job in sweep},
                         {(n, h) for n in (64, 128, 300) for h in (3, 6, 9)})
        self.assertEqual({(job["episodes"], job["planner"]["method"]) for job in sweep}, {(50, "jepa")})
