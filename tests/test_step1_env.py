"""Test script for Step 1: Environment Setup Verification."""

import sys
import subprocess
import time
import requests
from pathlib import Path


def test_python_imports() -> bool:
    """Test that all required packages can be imported."""
    print("Testing Python imports...")
    required_packages = [
        "yaml",
        "dotenv",
        "sentence_transformers",
        "qdrant_client",
        "groq",
        "unstructured",
        "langchain",
        "pandas",
        "numpy",
        "PIL",
        "tqdm",
        "fastapi",
        "uvicorn",
        "pytest",
    ]

    failed = []
    for pkg in required_packages:
        try:
            __import__(pkg)
            print(f"  [OK] {pkg}")
        except ImportError as e:
            print(f"  [FAIL] {pkg} - {e}")
            failed.append(pkg)

    if failed:
        print(f"\nFailed imports: {failed}")
        return False
    print("All imports successful!")
    return True


def test_config_loading() -> bool:
    """Test configuration loading."""
    print("\nTesting configuration loading...")
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
        from config import config

        # Check key config values
        assert config.embedding_model == "BAAI/bge-small-en-v1.5"
        assert config.llm_model == "llama-3.1-70b-versatile"
        assert config.qdrant_host == "localhost"
        assert config.qdrant_port == 6333
        print("  [OK] Config loaded correctly")
        print(f"  Embedding model: {config.embedding_model}")
        print(f"  LLM model: {config.llm_model}")
        print(f"  Qdrant: {config.qdrant_host}:{config.qdrant_port}")
        return True
    except Exception as e:
        print(f"  ✗ Config loading failed: {e}")
        return False


def test_docker_compose() -> bool:
    """Test docker-compose file validity."""
    print("\nTesting docker-compose.yml...")
    compose_path = Path(__file__).parent.parent / "docker-compose.yml"
    if not compose_path.exists():
        print("  ✗ docker-compose.yml not found")
        return False

    try:
        result = subprocess.run(
            ["docker", "compose", "config"],
            cwd=Path(__file__).parent.parent,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            print("  [OK] docker-compose.yml is valid")
            return True
        else:
            print(f"  [FAIL] docker-compose config failed: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("  [FAIL] docker-compose config timed out")
        return False
    except FileNotFoundError:
        print("  [WARN] Docker not installed - skipping docker-compose test")
        return True


def test_qdrant_connection() -> bool:
    """Test Qdrant connection (if running)."""
    print("\nTesting Qdrant connection...")
    try:
        response = requests.get("http://localhost:6333/healthz", timeout=5)
        if response.status_code == 200:
            print("  [OK] Qdrant is running and healthy")
            return True
        else:
            print(f"  [WARN] Qdrant responded with status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("  [WARN] Qdrant not running (start with: docker compose up -d)")
        return False
    except Exception as e:
        print(f"  [FAIL] Qdrant connection error: {e}")
        return False


def test_groq_api_key() -> bool:
    """Test if Groq API key is set."""
    print("\nTesting Groq API key...")
    import os
    api_key = os.getenv("GROQ_API_KEY")
    if api_key and api_key != "your_groq_api_key_here":
        print("  [OK] GROQ_API_KEY is set")
        return True
    else:
        print("  [WARN] GROQ_API_KEY not set (required for LLM calls)")
        print("     Get free key at: https://console.groq.com/keys")
        print("     Add to .env file: GROQ_API_KEY=your_key")
        return False


def main():
    """Run all environment tests."""
    print("=" * 60)
    print("Step 1: Environment Setup Verification")
    print("=" * 60)

    results = []

    results.append(("Python Imports", test_python_imports()))
    results.append(("Config Loading", test_config_loading()))
    results.append(("Docker Compose", test_docker_compose()))
    results.append(("Qdrant Connection", test_qdrant_connection()))
    results.append(("Groq API Key", test_groq_api_key()))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL/WARN"
        print(f"  {name}: {status}")
        if not passed and name in ["Python Imports", "Config Loading"]:
            all_passed = False

    if all_passed:
        print("\n[PASS] Step 1 verification PASSED - Ready for Step 2!")
    else:
        print("\n[FAIL] Step 1 verification FAILED - Fix issues before proceeding")
        sys.exit(1)


if __name__ == "__main__":
    main()