#!/usr/bin/env python3
"""
Import validation test - Check if src module imports work correctly
"""

import sys
from pathlib import Path

# Add project root to Python path (same as demo script)
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

print("🔍 Testing import resolution...")
print(f"Project root: {project_root}")
print(f"Python path includes: {str(project_root) in sys.path}")

# Test basic dependencies
try:
    import numpy as np
    print("✅ numpy imported successfully")
except ImportError as e:
    print(f"❌ numpy import failed: {e}")

try:
    import networkx as nx
    print("✅ networkx imported successfully")
except ImportError as e:
    print(f"❌ networkx import failed: {e}")

# Test src module imports
try:
    from src.ignorance_mapping import ContemplativeIgnoranceMapper
    print("✅ ContemplativeIgnoranceMapper imported successfully")
except ImportError as e:
    print(f"❌ ContemplativeIgnoranceMapper import failed: {e}")

try:
    from src.creative_ignorance_mapping import CreativeIgnoranceMapper
    print("✅ CreativeIgnoranceMapper imported successfully")
except ImportError as e:
    print(f"❌ CreativeIgnoranceMapper import failed: {e}")

print("\n🧪 Testing basic functionality...")
try:
    mapper = CreativeIgnoranceMapper()
    test_result = mapper.map_creative_ignorance("This is a test statement about art.")
    print("✅ CreativeIgnoranceMapper.map_creative_ignorance() works")
    print(f"   Found {len(test_result.get('creative_voids', []))} voids")
    print(f"   Creative potential score: {test_result.get('creative_potential_score', 0)}")
except Exception as e:
    print(f"❌ Functionality test failed: {e}")

print("\n🎯 Import resolution test complete.")
