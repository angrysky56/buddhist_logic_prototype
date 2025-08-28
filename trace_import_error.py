#!/usr/bin/env python3
"""
Precise error tracing script
Gets full traceback to identify exact location of import error
"""

import sys
from pathlib import Path
import traceback

# Add project root to Python path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

print("🔍 Tracing import error with full traceback...")
print(f"Project root: {project_root}")

try:
    print("\n📍 Step 1: Testing base ignorance mapping import...")
    from src.ignorance_mapping import ContemplativeIgnoranceMapper
    print("✅ ContemplativeIgnoranceMapper imported successfully")
    
except ImportError as e:
    print(f"❌ ContemplativeIgnoranceMapper import failed:")
    print(f"Error: {e}")
    print("\n📋 FULL TRACEBACK:")
    traceback.print_exc()
    sys.exit(1)

try:
    print("\n📍 Step 2: Testing creative ignorance mapping import...")
    from src.creative_ignorance_mapping import CreativeIgnoranceMapper  
    print("✅ CreativeIgnoranceMapper imported successfully")
    
except ImportError as e:
    print(f"❌ CreativeIgnoranceMapper import failed:")
    print(f"Error: {e}")  
    print("\n📋 FULL TRACEBACK:")
    traceback.print_exc()
    sys.exit(1)

print("\n🎯 All imports successful!")
