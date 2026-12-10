"""Loads the test applications used to exercise the workflow."""

import json
import os
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Test Case Data - Loaded from JSON

# Load comprehensive test cases from JSON file
TEST_DATA_PATH = next((name for name in ("mortgage_test_cases (1).json", "mortgage_test_cases.json") if os.path.exists(name)), None)
if TEST_DATA_PATH is None:
    raise FileNotFoundError("No mortgage test-case JSON file found. Expected mortgage_test_cases (1).json or mortgage_test_cases.json.")
print(f"📁 Loading test cases from {TEST_DATA_PATH}...")
with open(TEST_DATA_PATH, 'r') as f:
    test_data = json.load(f)

# Extract the three test cases
test_case_1 = test_data['test_cases'][0]  # Strong Approval - Sarah Johnson
test_case_2 = test_data['test_cases'][1]  # Marginal - Michael Chen
test_case_3 = test_data['test_cases'][2]  # Denial - Robert Martinez

print("✅ Test cases loaded successfully!\n")
print("🧪 Test Case Summary:")
print(f"  1. {test_case_1['case_id']}: {test_case_1['name']}")
print(f"     - Credit Score: {test_case_1['credit_score']}")
print(f"     - Expected: {test_case_1['expected_decision']}\n")

print(f"  2. {test_case_2['case_id']}: {test_case_2['name']}")
print(f"     - Credit Score: {test_case_2['credit_score']}")
print(f"     - Expected: {test_case_2['expected_decision']}\n")

print(f"  3. {test_case_3['case_id']}: {test_case_3['name']}")
print(f"     - Credit Score: {test_case_3['credit_score']}")
print(f"     - Expected: {test_case_3['expected_decision']}\n")

print("📊 All test cases include comprehensive PII data:")
print("   ✓ Full names, SSN, email, phone, address")
print("   ✓ Detailed credit history with notes")
print("   ✓ Employment history and income details")
print("   ✓ Asset verification with deposit explanations")
print("   ✓ Property condition and repair requirements")
