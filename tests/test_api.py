# tests/test_api.py
import unittest
import os

class TestMLPipelineStructure(unittest.TestCase):
    
    def test_model_artifacts_exist(self):
        """Check if the trained model files exist before deployment"""
        # The churn model should exist if training ran successfully
        self.assertTrue(os.path.exists("model.pkl"), "model.pkl artifact is missing!")
        
    def test_sales_model_artifact_exists(self):
        """Check if the sales model file exists"""
        self.assertTrue(os.path.exists("sales_model.pkl"), "sales_model.pkl artifact is missing!")

    def test_data_directory_not_empty(self):
        """Verify that datasets are present in the data folder"""
        self.assertTrue(os.path.exists("data/customer_churn.csv"))
        self.assertTrue(os.path.exists("data/supermarket_sales.csv"))

if __name__ == "__main__":
    unittest.main()