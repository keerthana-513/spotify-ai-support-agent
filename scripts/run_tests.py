"""
Standalone test runner using standard library (no external pytest dependency required).
"""
import sys
import traceback
from pathlib import Path

# Add workspace to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

test_modules = [
    "tests.test_data_pipeline",
    "tests.test_intent_classifier",
    "tests.test_escalation_engine",
    "tests.test_reply_generator",
    "tests.test_end_to_end",
]

total_passed = 0
total_failed = 0

print("=" * 60)
print("             Running Unit Test Suite                       ")
print("=" * 60)

for mod_name in test_modules:
    mod = __import__(mod_name, fromlist=["*"])
    test_funcs = [getattr(mod, name) for name in dir(mod) if name.startswith("test_") and callable(getattr(mod, name))]
    
    print(f"\nModule: {mod_name} ({len(test_funcs)} tests)")
    for func in test_funcs:
        try:
            func()
            print(f"  [PASS] {func.__name__}")
            total_passed += 1
        except Exception as e:
            print(f"  [FAIL] {func.__name__}: {e}")
            traceback.print_exc()
            total_failed += 1

print("\n" + "=" * 60)
print(f"Results: {total_passed} passed, {total_failed} failed")
print("=" * 60)

if total_failed > 0:
    sys.exit(1)
