import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import compute_disparate_impact_audit, redact_pii


class TestFairnessFeatures(unittest.TestCase):
    def test_redact_pii_removes_identifiers(self):
        sample = (
            "Jane Doe\n"
            "jane.doe@example.com | +1 555-123-4567\n"
            "123 Oak Street, Austin, TX\n"
            "https://linkedin.com/in/janedoe\n"
            "Age: 29 | Pronouns: she/her | Graduated in 2018\n"
            "Skills: Python, PostgreSQL, Docker"
        )
        redacted, counts = redact_pii(sample)
        self.assertNotIn("Jane Doe", redacted)
        self.assertNotIn("jane.doe@example.com", redacted)
        self.assertNotIn("555-123-4567", redacted)
        self.assertNotIn("linkedin.com", redacted)
        self.assertIn("Python, PostgreSQL, Docker", redacted)
        self.assertGreaterEqual(counts["name"], 1)
        self.assertEqual(counts["email"], 1)
        self.assertEqual(counts["phone"], 1)
        self.assertEqual(counts["url"], 1)
        self.assertGreaterEqual(counts["gender"], 2)

    def test_disparate_impact_four_fifths_rule(self):
        candidates = [
            {"filename": "c1.txt", "status": "Selected"},
            {"filename": "c2.txt", "status": "Selected"},
            {"filename": "c3.txt", "status": "Rejected"},
            {"filename": "c4.txt", "status": "Rejected"},
        ]
        demographics = [
            {"filename": "c1.txt", "gender": "Male", "age_group": "25-34", "ethnicity": "White"},
            {"filename": "c2.txt", "gender": "Male", "age_group": "25-34", "ethnicity": "Asian"},
            {"filename": "c3.txt", "gender": "Female", "age_group": "25-34", "ethnicity": "Asian"},
            {"filename": "c4.txt", "gender": "Female", "age_group": "35-44", "ethnicity": "White"},
        ]
        audit = compute_disparate_impact_audit(candidates, demographics)
        self.assertIn("gender", audit)
        self.assertEqual(audit["gender"]["disparate_impact_ratio"], 0.0)
        self.assertTrue(audit["gender"]["adverse_impact"])
        self.assertEqual(audit["gender"]["flag"], "ADVERSE IMPACT")
        self.assertTrue(audit["gender"]["small_sample_warning"])


if __name__ == "__main__":
    unittest.main()

