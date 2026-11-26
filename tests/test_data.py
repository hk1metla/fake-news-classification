import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fake_news import prepare_data, split_data


class DataIntegrityTests(unittest.TestCase):
    def test_normalized_duplicates_and_conflicting_labels_do_not_leak(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            words = "amber birch cedar delta elm fir gold hazel iris jade kelp lime maple north oak pine quartz rose spruce teal umber violet willow xenon yarrow zinc".split()
            for filename, prefix in [("True.csv", "official"), ("Fake.csv", "fabricated")]:
                rows = [{"title": prefix + " " + word, "text": "demonstration article"} for word in words]
                rows += [rows[0], {"title": "conflicting shared article", "text": "same content"}]
                pd.DataFrame(rows).to_csv(root/filename, index=False)
            data, audit = prepare_data(root, use_nltk=False)
            self.assertEqual(audit["duplicates_removed"], 2)
            self.assertEqual(audit["conflicting_rows_removed"], 2)
            train, validation, test = split_data(data, 42)
            self.assertFalse(set(train.article_id) & set(test.article_id))
            self.assertFalse(set(validation.article_id) & set(test.article_id))


if __name__ == "__main__":
    unittest.main()
