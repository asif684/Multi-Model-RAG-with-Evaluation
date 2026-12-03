"""Test script for Step 11: CLI / API Interface."""

import sys
import os
import subprocess
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_cli_help():
    """Test CLI help command."""
    print("Testing CLI help...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "src.cli.main", "--help"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
        )

        if result.returncode == 0:
            print("  [OK] CLI help works")
            print(f"       Output lines: {len(result.stdout.splitlines())}")
            return True
        else:
            print(f"  [FAIL] CLI help failed: {result.stderr}")
            return False

    except Exception as e:
        print(f"  [FAIL] CLI help test failed: {e}")
        return False


def test_cli_init():
    """Test CLI init command."""
    print("\nTesting CLI init...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "src.cli.main", "init"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
        )

        if result.returncode == 0:
            print("  [OK] CLI init works")
            print(f"       Output lines: {len(result.stdout.splitlines())}")
            return True
        else:
            print(f"  [FAIL] CLI init failed: {result.stderr}")
            return False

    except Exception as e:
        print(f"  [FAIL] CLI init test failed: {e}")
        return False


def test_cli_stats():
    """Test CLI stats command."""
    print("\nTesting CLI stats...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "src.cli.main", "stats"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
        )

        if result.returncode == 0:
            print("  [OK] CLI stats works")
            print(f"       Output lines: {len(result.stdout.splitlines())}")
            return True
        else:
            print(f"  [FAIL] CLI stats failed: {result.stderr}")
            return False

    except Exception as e:
        print(f"  [FAIL] CLI stats test failed: {e}")
        return False


def test_cli_ingest_help():
    """Test CLI ingest help."""
    print("\nTesting CLI ingest help...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "src.cli.main", "ingest", "--help"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
        )

        if result.returncode == 0:
            print("  [OK] CLI ingest help works")
            return True
        else:
            print(f"  [FAIL] CLI ingest help failed: {result.stderr}")
            return False

    except Exception as e:
        print(f"  [FAIL] CLI ingest help test failed: {e}")
        return False


def test_cli_query_help():
    """Test CLI query help."""
    print("\nTesting CLI query help...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "src.cli.main", "query", "--help"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
        )

        if result.returncode == 0:
            print("  [OK] CLI query help works")
            return True
        else:
            print(f"  [FAIL] CLI query help failed: {result.stderr}")
            return False

    except Exception as e:
        print(f"  [FAIL] CLI query help test failed: {e}")
        return False


def test_cli_evaluate_help():
    """Test CLI evaluate help."""
    print("\nTesting CLI evaluate help...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "src.cli.main", "evaluate", "--help"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
        )

        if result.returncode == 0:
            print("  [OK] CLI evaluate help works")
            return True
        else:
            print(f"  [FAIL] CLI evaluate help failed: {result.stderr}")
            return False

    except Exception as e:
        print(f"  [FAIL] CLI evaluate help test failed: {e}")
        return False


def test_api_server_import():
    """Test that API server can be imported."""
    print("\nTesting API server import...")
    try:
        from api.server import app

        print("  [OK] API server imported successfully")
        print(f"       App title: {app.title}")
        print(f"       Routes: {len(app.routes)}")
        return True

    except Exception as e:
        print(f"  [FAIL] API server import failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_api_routes():
    """Test API routes are defined."""
    print("\nTesting API routes...")
    try:
        from api.server import app

        routes = [route.path for route in app.routes]
        expected_routes = ["/health", "/query", "/ingest", "/evaluate", "/stats", "/config"]

        print(f"  [OK] Found {len(routes)} routes")
        for route in expected_routes:
            if route in routes:
                print(f"       [OK] {route}")
            else:
                print(f"       [MISSING] {route}")

        # Also check that we have all expected routes
        missing = [r for r in expected_routes if r not in routes]
        if missing:
            print(f"  [FAIL] Missing routes: {missing}")
            return False

        return True

        return all(r in routes for r in expected_routes)

    except Exception as e:
        print(f"  [FAIL] API routes test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all CLI/API tests."""
    print("=" * 60)
    print("Step 11: CLI / API Interface Verification")
    print("=" * 60)

    results = []
    results.append(("CLI Help", test_cli_help()))
    results.append(("CLI Init", test_cli_init()))
    results.append(("CLI Stats", test_cli_stats()))
    results.append(("CLI Ingest Help", test_cli_ingest_help()))
    results.append(("CLI Query Help", test_cli_query_help()))
    results.append(("CLI Evaluate Help", test_cli_evaluate_help()))
    results.append(("API Server Import", test_api_server_import()))
    results.append(("API Routes", test_api_routes()))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    if all_passed:
        print("\n[PASS] Step 11 verification PASSED - Project Complete!")
        return 0
    else:
        print("\n[FAIL] Step 11 verification FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())