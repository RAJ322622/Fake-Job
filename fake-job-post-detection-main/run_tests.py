#!/usr/bin/env python3
"""
Comprehensive test runner for Fake Job Post Detection System.
Runs all tests and provides detailed reporting.
"""

import sys
import os
import subprocess
import time
from pathlib import Path
import argparse

def setup_test_environment():
    """Setup the test environment."""
    print("Setting up test environment...")
    
    # Create necessary directories
    directories = ['data/raw', 'data/processed', 'data/train', 'data/validation', 'data/test', 
                   'models', 'models/checkpoints', 'results', 'logs', 'results/plots']
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("SUCCESS: Test environment setup complete!")

def run_basic_tests():
    """Run basic unit tests."""
    print("\nRunning basic unit tests...")
    print("-" * 40)
    
    try:
        result = subprocess.run([sys.executable, "tests/test_basic.py"], 
                              capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✅ Basic tests passed!")
            return True
        else:
            print("❌ Basic tests failed!")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Basic tests timed out!")
        return False
    except Exception as e:
        print(f"❌ Error running basic tests: {e}")
        return False

def run_comprehensive_tests():
    """Run comprehensive tests."""
    print("\nRunning comprehensive tests...")
    print("-" * 40)
    
    try:
        result = subprocess.run([sys.executable, "tests/test_comprehensive.py"], 
                              capture_output=True, text=True, timeout=600)
        
        if result.returncode == 0:
            print("✅ Comprehensive tests passed!")
            return True
        else:
            print("❌ Comprehensive tests failed!")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Comprehensive tests timed out!")
        return False
    except Exception as e:
        print(f"❌ Error running comprehensive tests: {e}")
        return False

def run_pytest():
    """Run tests using pytest."""
    print("\nRunning tests with pytest...")
    print("-" * 40)
    
    try:
        result = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"], 
                              capture_output=True, text=True, timeout=600)
        
        if result.returncode == 0:
            print("✅ Pytest tests passed!")
            return True
        else:
            print("❌ Pytest tests failed!")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Pytest tests timed out!")
        return False
    except Exception as e:
        print(f"❌ Error running pytest: {e}")
        return False

def run_example_usage():
    """Run the example usage script."""
    print("\nRunning example usage...")
    print("-" * 40)
    
    try:
        result = subprocess.run([sys.executable, "example_usage.py"], 
                              capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✅ Example usage completed successfully!")
            return True
        else:
            print("❌ Example usage failed!")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Example usage timed out!")
        return False
    except Exception as e:
        print(f"❌ Error running example usage: {e}")
        return False

def check_imports():
    """Check if all modules can be imported."""
    print("\nChecking module imports...")
    print("-" * 40)
    
    modules_to_check = [
        'src.data.download_dataset',
        'src.data.preprocess',
        'src.models.base_model',
        'src.models.lstm_model',
        'src.models.bert_model',
        'src.models.train',
        'src.models.evaluate',
        'src.models.predict',
        'src.api.app',
        'src.utils.helpers'
    ]
    
    failed_imports = []
    
    for module in modules_to_check:
        try:
            __import__(module)
            print(f"SUCCESS: {module}")
        except ImportError as e:
            print(f"FAIL: {module}: {e}")
            failed_imports.append(module)
        except Exception as e:
            print(f"WARNING: {module}: {e}")
    
    if failed_imports:
        print(f"\nFAIL: {len(failed_imports)} modules failed to import")
        return False
    else:
        print("\nSUCCESS: All modules imported successfully!")
        return True

def generate_test_report(results):
    """Generate a test report."""
    print("\nTest Report")
    print("=" * 50)
    
    total_tests = len(results)
    passed_tests = sum(1 for result in results.values() if result)
    failed_tests = total_tests - passed_tests
    
    print(f"Total Tests: {total_tests}")
            print(f"Passed: {passed_tests} PASS")
        print(f"Failed: {failed_tests} FAIL")
    print(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
    
    print("\nDetailed Results:")
    for test_name, result in results.items():
        status = "PASS" if result else "FAIL"
        print(f"  {test_name}: {status}")
    
    if failed_tests == 0:
        print("\nSUCCESS: All tests passed! The system is ready to use.")
    else:
        print(f"\nWARNING: {failed_tests} tests failed. Please check the errors above.")
    
    return failed_tests == 0

def main():
    """Main test runner function."""
    parser = argparse.ArgumentParser(description='Run tests for Fake Job Post Detection System')
    parser.add_argument('--basic', action='store_true', help='Run only basic tests')
    parser.add_argument('--comprehensive', action='store_true', help='Run only comprehensive tests')
    parser.add_argument('--pytest', action='store_true', help='Run tests with pytest')
    parser.add_argument('--example', action='store_true', help='Run only example usage')
    parser.add_argument('--imports', action='store_true', help='Check only module imports')
    parser.add_argument('--all', action='store_true', help='Run all tests (default)')
    
    args = parser.parse_args()
    
    print("Fake Job Post Detection System - Test Runner")
    print("=" * 60)
    
    # Setup environment
    setup_test_environment()
    
    # Determine which tests to run
    if args.basic:
        tests_to_run = ['basic']
    elif args.comprehensive:
        tests_to_run = ['comprehensive']
    elif args.pytest:
        tests_to_run = ['pytest']
    elif args.example:
        tests_to_run = ['example']
    elif args.imports:
        tests_to_run = ['imports']
    else:
        # Default: run all tests
        tests_to_run = ['imports', 'basic', 'comprehensive', 'pytest', 'example']
    
    # Run tests
    results = {}
    start_time = time.time()
    
    if 'imports' in tests_to_run:
        results['Module Imports'] = check_imports()
    
    if 'basic' in tests_to_run:
        results['Basic Tests'] = run_basic_tests()
    
    if 'comprehensive' in tests_to_run:
        results['Comprehensive Tests'] = run_comprehensive_tests()
    
    if 'pytest' in tests_to_run:
        results['Pytest Tests'] = run_pytest()
    
    if 'example' in tests_to_run:
        results['Example Usage'] = run_example_usage()
    
    # Generate report
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\nTotal test duration: {duration:.2f} seconds")
    
    success = generate_test_report(results)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
