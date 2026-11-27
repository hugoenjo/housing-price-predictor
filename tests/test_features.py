
import unittest
import pandas as pd

from housing_predictor.features import create_features


class TestFeatureEngineering(unittest.TestCase):

    def setUp(self):
        self.X = pd.DataFrame({
            "AveRooms": [6.0, 4.0],
            "AveBedrms": [2.0, 1.0],
            "AveOccup": [3.0, 2.0]
        })

    def test_create_features(self):
        result = create_features(self.X)

        self.assertIn("RoomsPerOccupant", result.columns)
        self.assertIn("BedroomsRatio", result.columns)

    def test_rooms_per_occupant(self):
        result = create_features(self.X)

        self.assertAlmostEqual(result["RoomsPerOccupant"].iloc[0], 2.0)
        self.assertAlmostEqual(result["RoomsPerOccupant"].iloc[1], 2.0)

    def test_bedrooms_ratio(self):
        result = create_features(self.X)

        self.assertAlmostEqual(result["BedroomsRatio"].iloc[0], 1 / 3)
        self.assertAlmostEqual(result["BedroomsRatio"].iloc[1], 1 / 4)

    def test_original_data_is_not_modified(self):
        original = self.X.copy()

        create_features(self.X)

        pd.testing.assert_frame_equal(self.X, original)

    def test_missing_columns(self):
        incomplete = self.X.drop(columns=["AveOccup"])

        with self.assertRaises(ValueError):
            create_features(incomplete)


if __name__ == "__main__":
    unittest.main()
